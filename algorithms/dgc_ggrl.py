"""
Dynamic Governance-Constrained GGRL (DGC-GGRL) — Stage 1 Implementation.

Central research contribution:
    Agent-specific constraint adaptation under dynamic, heterogeneous authorization
    changes in cooperative multi-agent reinforcement learning.

Key architectural & algorithmic design (research_redesign_v2):
1. Spatial Interaction Graph Encoder: InteractionGNN over physical proximity G_int.
2. Directed Governance Graph Encoder: DirectedGovernanceGNN (DirectedGraphConv)
   over directed oversight/trust graph G_gov (j -> i: i receives from j).
3. Residual Governance Fusion: z_i = LayerNorm(ReLU(W_F [hL_i || hG_i || phi_i^ego] + b_F))
   preserving unsmoothed per-agent permission/reputation identity.
4. Fully Decoupled Per-Agent Critics:
   - Reward Critic V^R(s) in R^N over raw centralized state s = [o_1, phi_1, ..., o_N, phi_N].
   - Cost Critic   V^C(s) in R^N over raw centralized state s = [o_1, phi_1, ..., o_N, phi_N].
   - ZERO critic gradients flow into actor GNN encoders or actor heads.
   - Three strictly disjoint optimizers (no retain_graph=True needed).
5. Applicable-Agent Masked Cost & PID-Lagrangian Control:
   - m_{i,t} = 1(p_{i,t} != FULL); c_{i,t} = m_{i,t} * v_{i,t} (masked EXACTLY ONCE).
   - Per-agent cost GAE producing A^C, C_hat in R^{T x N}.
   - A_net = A^R - lambda_t * A^C (normalized ONCE across batch, NO re-masking of A^C).
   - Discounted masked cost J_C^disc passed to PIDLagrangianController.
   - Locked primary defaults: d=0.03, lambda_0=0.0, K_P=0.5, K_I=0.05, K_D=0.1,
     alpha_D=0.2, rho_I=1.0, lambda_max=20.0.
6. Strict temporal alignment:
   - Raises ValueError if any rollout step lacks its stored governance snapshot.
   - Preserves existing algorithms/ggrl.py completely untouched.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from models.actor_critic import ObservationEncoder, DecentralizedActor, CentralizedCritic
from models.gnn_encoders import InteractionGNN, GovernanceGNN, DirectedGovernanceGNN
from models.graph_fusion import ResidualGovernanceFusion
from models.graph_utils import build_interaction_graph
from algorithms.buffer import MultiAgentRolloutBuffer
from algorithms.pid_lagrangian import PIDLagrangianController


def _build_centralized_state(
    obs_dict: Dict[str, Any],
    gov_node_feats: Any,
    agent_ids: List[str],
    device: torch.device,
) -> torch.Tensor:
    """Concatenate [o_1, phi_1, ..., o_N, phi_N] deterministically on device."""
    if not isinstance(gov_node_feats, torch.Tensor):
        gov_t = torch.tensor(gov_node_feats, dtype=torch.float32, device=device)
    else:
        gov_t = gov_node_feats.to(device=device, dtype=torch.float32)

    parts = []
    for i, aid in enumerate(agent_ids):
        o_val = obs_dict[aid]
        if not isinstance(o_val, torch.Tensor):
            o_t = torch.tensor(o_val, dtype=torch.float32, device=device)
        else:
            o_t = o_val.to(device=device, dtype=torch.float32)
        parts.append(o_t)
        parts.append(gov_t[i])
    return torch.cat(parts, dim=-1)


def _compute_group_l2_norm(params: List[nn.Parameter]) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            sq += float(p.grad.detach().data.norm(2).item() ** 2)
    return float(sq ** 0.5)


class DGCGGRL:
    """
    Dynamic Governance-Constrained Graph Reinforcement Learning (DGC-GGRL).
    """

    def __init__(
        self,
        agent_obs_dims: Dict[str, int],
        agent_act_dims: Dict[str, int],
        latent_dim: int = 64,
        hidden_dim: int = 64,
        gov_feat_dim: int = 4,
        comm_radius: float = 0.80,
        lr_actor: float = 5e-4,
        lr_critic: float = 1e-3,
        clip_param: float = 0.2,
        ppo_epochs: int = 4,
        batch_size: int = 32,
        entropy_coef: float = 0.01,
        value_loss_coef: float = 0.5,
        cost_value_loss_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        # Locked PID-Lagrangian defaults
        controller_mode: str = "pid",
        target_budget: float = 0.03,
        lambda_init: float = 0.0,
        kp: float = 0.5,
        ki: float = 0.05,
        kd: float = 0.1,
        alpha_d: float = 0.2,
        rho_i: float = 1.0,
        lambda_max: float = 20.0,
        fixed_lambda: float = 1.0,
        eta_lambda: float = 0.05,
        # Architectural toggles (for single-factor ablations A1/A2/A4 & scaling)
        use_ego_skip: bool = True,
        use_directed_gov_conv: bool = True,
        use_applicable_mask: bool = True,
        share_actors: bool = False,
        device: Optional[torch.device] = None,
    ):
        self.agent_ids = sorted(list(agent_obs_dims.keys()))
        self.num_agents = len(self.agent_ids)
        self.gov_feat_dim = int(gov_feat_dim)
        self.comm_radius = float(comm_radius)
        self.gamma = float(gamma)
        self.clip_param = float(clip_param)
        self.ppo_epochs = int(ppo_epochs)
        self.batch_size = int(batch_size)
        self.entropy_coef = float(entropy_coef)
        self.value_loss_coef = float(value_loss_coef)
        self.cost_value_loss_coef = float(cost_value_loss_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.use_ego_skip = bool(use_ego_skip)
        self.use_directed_gov_conv = bool(use_directed_gov_conv)
        self.use_applicable_mask = bool(use_applicable_mask)
        self.share_actors = bool(share_actors)
        self.controller_mode = str(controller_mode).lower()
        self.device = device if device is not None else torch.device("cpu")

        # Validate controller mode
        if self.controller_mode == "pid":
            self.pid_controller = PIDLagrangianController(
                target_budget=target_budget,
                lambda_init=lambda_init,
                kp=kp,
                ki=ki,
                kd=kd,
                alpha_d=alpha_d,
                rho_i=rho_i,
                lambda_max=lambda_max,
            )
        elif self.controller_mode == "dual_ascent":
            self.pid_controller = PIDLagrangianController.make_dual_ascent(
                target_budget=target_budget,
                eta_lambda=eta_lambda,
                lambda_init=lambda_init,
                lambda_max=lambda_max,
            )
        elif self.controller_mode == "fixed":
            self.pid_controller = PIDLagrangianController.make_fixed(
                lambda_val=fixed_lambda,
                target_budget=target_budget,
            )
        else:
            raise ValueError(
                f"Unsupported controller_mode='{controller_mode}'. Expected 'pid', 'dual_ascent', or 'fixed'."
            )

        # ---- ACTOR-ONLY ENCODERS & DUAL GRAPH ----
        if self.share_actors:
            obs_dims_set = {agent_obs_dims[aid] for aid in self.agent_ids}
            act_dims_set = {agent_act_dims[aid] for aid in self.agent_ids}
            if len(obs_dims_set) != 1 or len(act_dims_set) != 1:
                raise ValueError("share_actors=True requires homogeneous obs/act dimensions across agents.")
            shared_obs_dim = next(iter(obs_dims_set))
            shared_act_dim = next(iter(act_dims_set))
            self.shared_obs_encoder: Optional[nn.Module] = nn.Sequential(
                nn.Linear(shared_obs_dim, latent_dim),
                nn.LayerNorm(latent_dim),
                nn.ReLU(),
            ).to(self.device)
            self.obs_encoder: Optional[ObservationEncoder] = None
            self.shared_actor: Optional[DecentralizedActor] = DecentralizedActor(
                in_dim=hidden_dim, act_dim=shared_act_dim, hidden_dim=hidden_dim
            ).to(self.device)
            self.actors: Optional[nn.ModuleDict] = None
        else:
            self.shared_obs_encoder = None
            self.obs_encoder = ObservationEncoder(agent_obs_dims, latent_dim=latent_dim).to(self.device)
            self.shared_actor = None
            self.actors = nn.ModuleDict({
                aid: DecentralizedActor(in_dim=hidden_dim, act_dim=agent_act_dims[aid], hidden_dim=hidden_dim)
                for aid in self.agent_ids
            }).to(self.device)

        self.gov_encoder = nn.Linear(self.gov_feat_dim, latent_dim).to(self.device)
        self.interaction_gnn = InteractionGNN(
            in_features=latent_dim, hidden_dim=hidden_dim, out_dim=hidden_dim
        ).to(self.device)
        if self.use_directed_gov_conv:
            self.governance_gnn: nn.Module = DirectedGovernanceGNN(
                in_features=latent_dim, hidden_dim=hidden_dim, out_dim=hidden_dim
            ).to(self.device)
        else:
            self.governance_gnn = GovernanceGNN(
                in_features=latent_dim, hidden_dim=hidden_dim, out_dim=hidden_dim
            ).to(self.device)

        self.fusion = ResidualGovernanceFusion(
            interaction_dim=hidden_dim,
            governance_dim=hidden_dim,
            ego_gov_dim=self.gov_feat_dim if self.use_ego_skip else 0,
            out_dim=hidden_dim,
        ).to(self.device)

        # ---- SEPARATE DECOUPLED PER-AGENT CRITICS (ZERO SHARED WEIGHTS) ----
        total_state_dim = sum(agent_obs_dims[aid] + self.gov_feat_dim for aid in self.agent_ids)
        self.reward_critic = CentralizedCritic(
            total_in_dim=total_state_dim, num_agents=self.num_agents, hidden_dim=128
        ).to(self.device)
        self.cost_critic = CentralizedCritic(
            total_in_dim=total_state_dim, num_agents=self.num_agents, hidden_dim=128
        ).to(self.device)

        # ---- STRICTLY DISJOINT PARAMETER GROUPS & OPTIMIZERS ----
        enc_modules = [self.gov_encoder, self.interaction_gnn, self.governance_gnn, self.fusion]
        if self.shared_obs_encoder is not None:
            enc_modules.insert(0, self.shared_obs_encoder)
        else:
            enc_modules.insert(0, self.obs_encoder)
        self._actor_encoder_params: List[nn.Parameter] = [
            p for m in enc_modules for p in m.parameters()
        ]
        if self.shared_actor is not None:
            self._actor_head_params: List[nn.Parameter] = list(self.shared_actor.parameters())
        else:
            self._actor_head_params = list(self.actors.parameters())
        self._reward_critic_params: List[nn.Parameter] = list(self.reward_critic.parameters())
        self._cost_critic_params: List[nn.Parameter] = list(self.cost_critic.parameters())

        # Sanity assert strict disjointness
        ids_a = {id(p) for p in self._actor_head_params}
        ids_e = {id(p) for p in self._actor_encoder_params}
        ids_r = {id(p) for p in self._reward_critic_params}
        ids_c = {id(p) for p in self._cost_critic_params}
        if (ids_a & ids_e) or (ids_a & ids_r) or (ids_a & ids_c) or (ids_e & ids_r) or (ids_e & ids_c) or (ids_r & ids_c):
            raise RuntimeError("DGC-GGRL optimizer parameter groups must be strictly disjoint.")

        self.actor_optimizer = optim.Adam(self._actor_head_params + self._actor_encoder_params, lr=lr_actor)
        self.reward_critic_optimizer = optim.Adam(self._reward_critic_params, lr=lr_critic)
        self.cost_critic_optimizer = optim.Adam(self._cost_critic_params, lr=lr_critic)

        self.buffer = MultiAgentRolloutBuffer(
            buffer_size=128,
            agent_ids=self.agent_ids,
            gamma=gamma,
            gae_lambda=gae_lambda,
            device=self.device,
        )

    def _get_actor(self, aid: str) -> DecentralizedActor:
        if self.shared_actor is not None:
            return self.shared_actor
        return self.actors[aid]

    def _encode_actor_features(
        self,
        obs_dict: Dict[str, Any],
        positions: Dict[str, Any],
        gov_node_feats: Any,
        gov_edges: Any,
        gov_weights: Any,
        agent_ids: Optional[List[str]] = None,
    ) -> torch.Tensor:
        """
        Forward pass for actor-only dual-graph encoder + residual ego-governance fusion.
        Supports variable-N zero-shot inference when share_actors=True.
        """
        active_ids = sorted(list(obs_dict.keys())) if agent_ids is None else list(agent_ids)
        obs_tensors = {
            k: (v.to(self.device, dtype=torch.float32) if isinstance(v, torch.Tensor)
                else torch.tensor(v, dtype=torch.float32, device=self.device))
            for k, v in obs_dict.items()
        }

        if self.shared_obs_encoder is not None:
            x = torch.stack([self.shared_obs_encoder(obs_tensors[k]) for k in active_ids], dim=0)
        else:
            x = self.obs_encoder(obs_tensors)

        inter_edges, inter_weights = build_interaction_graph(
            positions, comm_radius=self.comm_radius, device=self.device
        )
        h_l = self.interaction_gnn(x, inter_edges, inter_weights)

        gov_feats_t = (
            gov_node_feats.to(self.device, dtype=torch.float32)
            if isinstance(gov_node_feats, torch.Tensor)
            else torch.tensor(gov_node_feats, dtype=torch.float32, device=self.device)
        )
        gov_edges_t = (
            gov_edges.to(self.device, dtype=torch.long)
            if isinstance(gov_edges, torch.Tensor)
            else torch.tensor(gov_edges, dtype=torch.long, device=self.device)
        )
        gov_weights_t = (
            gov_weights.to(self.device, dtype=torch.float32)
            if isinstance(gov_weights, torch.Tensor)
            else torch.tensor(gov_weights, dtype=torch.float32, device=self.device)
        )

        x_g = self.gov_encoder(gov_feats_t)
        h_g = self.governance_gnn(x_g, gov_edges_t, gov_weights_t)

        z = self.fusion(h_l, h_g, phi_ego=gov_feats_t if self.use_ego_skip else None)
        return z

    def act(
        self,
        obs_dict: Dict[str, np.ndarray],
        positions: Dict[str, np.ndarray],
        gov_node_feats: Any,
        gov_edges: Any,
        gov_weights: Any,
        deterministic: bool = False,
        compute_values: bool = True,
    ) -> Tuple[Dict[str, int], Dict[str, float], np.ndarray, np.ndarray, float]:
        """
        Select actions from actor-only dual-graph representation.
        When compute_values=False (e.g., zero-shot N=8/10 inference), critics are skipped.
        """
        active_ids = sorted(list(obs_dict.keys()))
        with torch.no_grad():
            z = self._encode_actor_features(
                obs_dict, positions, gov_node_feats, gov_edges, gov_weights, agent_ids=active_ids
            )
            if compute_values:
                s_t = _build_centralized_state(obs_dict, gov_node_feats, self.agent_ids, self.device)
                r_values = self.reward_critic(s_t).cpu().numpy()
                c_values = self.cost_critic(s_t).cpu().numpy()
            else:
                r_values = np.zeros(len(active_ids), dtype=np.float32)
                c_values = np.zeros(len(active_ids), dtype=np.float32)

            actions: Dict[str, int] = {}
            log_probs: Dict[str, float] = {}
            entropies: List[float] = []
            for i, aid in enumerate(active_ids):
                act_t, lp_t, ent_t = self._get_actor(aid).get_action(z[i], deterministic=deterministic)
                actions[aid] = int(act_t.item())
                log_probs[aid] = float(lp_t.item())
                entropies.append(float(ent_t.item()))

        return actions, log_probs, r_values, c_values, float(np.mean(entropies)) if entropies else 0.0

    def update(self) -> Dict[str, float]:
        """
        Execute fully decoupled PPO + PID-Lagrangian update.
        Raises ValueError if any rollout step lacks its stored governance graph snapshot.
        """
        if len(self.buffer.dones_storage) == 0:
            return {}

        # Enforce strict temporal snapshot alignment (no live fallback allowed)
        self.buffer.validate_gov_snapshots()

        # Terminal bootstrap using decoupled critics on stored last snapshot
        last_obs = self.buffer.obs_storage[-1]
        last_gov_feats = self.buffer.gov_node_feats_storage[-1]
        with torch.no_grad():
            last_s = _build_centralized_state(last_obs, last_gov_feats, self.agent_ids, self.device)
            next_r_val = self.reward_critic(last_s).cpu().numpy()
            next_c_val = self.cost_critic(last_s).cpu().numpy()

        # Raw reward GAE + single-masked per-agent cost GAE
        rew_adv, rew_ret, cost_adv, cost_ret = self.buffer.compute_gae(
            next_value=next_r_val,
            use_augmented_reward=False,
            next_cost_value=next_c_val,
        )

        # Compute rollout constraint estimate J_C^(t) (masked exposure-normalized or unmasked A4 ablation)
        if self.use_applicable_mask:
            empirical_cost = self.buffer.compute_discounted_masked_cost(gamma=self.gamma)
        else:
            # Unmasked team-average denominator ablation (A4)
            t_steps = len(self.buffer.dones_storage)
            num = 0.0
            den = 0.0
            disc = 1.0
            for t in range(t_steps):
                num += disc * sum(float(self.buffer.cost_storage[t].get(aid, 0.0)) for aid in self.agent_ids)
                den += disc * self.num_agents
                disc = 1.0 if self.buffer.dones_storage[t] else disc * self.gamma
            empirical_cost = float(num / max(1.0, den))

        # PID-Lagrangian dual update (scalar, detached from autograd)
        pid_diag = self.pid_controller.update(empirical_cost)
        lam = pid_diag["lambda_val"]

        # Combine unnormalized advantages ONCE; do NOT re-mask A^C
        net_adv = rew_adv - lam * cost_adv
        adv_mean = float(np.mean(net_adv))
        adv_std = float(np.std(net_adv)) + 1e-8
        norm_adv = (net_adv - adv_mean) / adv_std

        total_actor_loss = 0.0
        total_r_critic_loss = 0.0
        total_c_critic_loss = 0.0
        total_entropy = 0.0
        update_steps = 0
        grad_accum = {
            "grad_norm_actor_pre": 0.0,
            "grad_norm_actor_post": 0.0,
            "grad_norm_shared_pre": 0.0,
            "grad_norm_shared_post": 0.0,
            "grad_norm_reward_critic_pre": 0.0,
            "grad_norm_reward_critic_post": 0.0,
            "grad_norm_cost_critic_pre": 0.0,
            "grad_norm_cost_critic_post": 0.0,
        }

        for _ in range(self.ppo_epochs):
            batches = self.buffer.get_batches(norm_adv, rew_ret, batch_size=self.batch_size)
            for b in batches:
                batch_obs = b["obs"]
                batch_pos = b["positions"]
                batch_actions = b["actions"]
                batch_old_lp = b["old_log_probs"]
                batch_adv = b["advantages"]
                batch_rew_ret = b["returns"]
                batch_idx = b["indices"]
                batch_cost_ret = torch.tensor(cost_ret[batch_idx], dtype=torch.float32, device=self.device)
                batch_gov_feats = b["gov_node_feats"]
                batch_gov_edges = b["gov_edge_index"]
                batch_gov_weights = b["gov_edge_weight"]

                policy_losses = []
                entropies = []
                cent_states = []

                for step_idx in range(len(batch_obs)):
                    z = self._encode_actor_features(
                        batch_obs[step_idx],
                        batch_pos[step_idx],
                        batch_gov_feats[step_idx],
                        batch_gov_edges[step_idx],
                        batch_gov_weights[step_idx],
                        agent_ids=self.agent_ids,
                    )
                    cent_states.append(
                        _build_centralized_state(
                            batch_obs[step_idx], batch_gov_feats[step_idx], self.agent_ids, self.device
                        )
                    )
                    for i, aid in enumerate(self.agent_ids):
                        act_i = torch.tensor(batch_actions[step_idx][aid], dtype=torch.long, device=self.device)
                        old_lp_i = torch.tensor(batch_old_lp[step_idx][aid], dtype=torch.float32, device=self.device)
                        new_lp, ent = self._get_actor(aid).evaluate_action(z[i], act_i)
                        ratio = torch.exp(new_lp - old_lp_i)
                        adv_i = batch_adv[step_idx, i]
                        surr1 = ratio * adv_i
                        surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_i
                        policy_losses.append(-torch.min(surr1, surr2))
                        entropies.append(ent)

                stacked_s = torch.stack(cent_states, dim=0)

                # 1. Actor update (completely independent graph — no retain_graph needed)
                actor_loss = torch.stack(policy_losses).mean()
                mean_ent = torch.stack(entropies).mean()
                total_actor_obj = actor_loss - self.entropy_coef * mean_ent

                self.actor_optimizer.zero_grad()
                total_actor_obj.backward()
                a_pre = float(nn.utils.clip_grad_norm_(self._actor_head_params, self.max_grad_norm).item())
                a_post = _compute_group_l2_norm(self._actor_head_params)
                e_pre = float(nn.utils.clip_grad_norm_(self._actor_encoder_params, self.max_grad_norm).item())
                e_post = _compute_group_l2_norm(self._actor_encoder_params)
                self.actor_optimizer.step()

                # 2. Reward Critic update (independent graph)
                r_preds = self.reward_critic(stacked_s)
                r_critic_loss = self.value_loss_coef * nn.functional.mse_loss(r_preds, batch_rew_ret)
                self.reward_critic_optimizer.zero_grad()
                r_critic_loss.backward()
                r_pre = float(nn.utils.clip_grad_norm_(self._reward_critic_params, self.max_grad_norm).item())
                r_post = _compute_group_l2_norm(self._reward_critic_params)
                self.reward_critic_optimizer.step()

                # 3. Cost Critic update (independent graph)
                c_preds = self.cost_critic(stacked_s)
                c_critic_loss = self.cost_value_loss_coef * nn.functional.mse_loss(c_preds, batch_cost_ret)
                self.cost_critic_optimizer.zero_grad()
                c_critic_loss.backward()
                c_pre = float(nn.utils.clip_grad_norm_(self._cost_critic_params, self.max_grad_norm).item())
                c_post = _compute_group_l2_norm(self._cost_critic_params)
                self.cost_critic_optimizer.step()

                total_actor_loss += float(actor_loss.item())
                total_r_critic_loss += float(r_critic_loss.item())
                total_c_critic_loss += float(c_critic_loss.item())
                total_entropy += float(mean_ent.item())
                grad_accum["grad_norm_actor_pre"] += a_pre
                grad_accum["grad_norm_actor_post"] += a_post
                grad_accum["grad_norm_shared_pre"] += e_pre
                grad_accum["grad_norm_shared_post"] += e_post
                grad_accum["grad_norm_reward_critic_pre"] += r_pre
                grad_accum["grad_norm_reward_critic_post"] += r_post
                grad_accum["grad_norm_cost_critic_pre"] += c_pre
                grad_accum["grad_norm_cost_critic_post"] += c_post
                update_steps += 1

        self.buffer.clear()
        denom = max(update_steps, 1)
        out = {
            "actor_loss": total_actor_loss / denom,
            "critic_loss": (total_r_critic_loss + total_c_critic_loss) / denom,
            "reward_critic_loss": total_r_critic_loss / denom,
            "cost_critic_loss": total_c_critic_loss / denom,
            "entropy": total_entropy / denom,
            "lagrange_multiplier": pid_diag["lambda_val"],
            "constraint_cost_est": pid_diag["empirical_cost"],
            "pid_error": pid_diag["error"],
            "pid_p_term": pid_diag["p_term"],
            "pid_i_term": pid_diag["i_term"],
            "pid_d_term": pid_diag["d_term"],
            "pid_integral_state": pid_diag["integral_state"],
        }
        for k, v in grad_accum.items():
            out[k] = v / denom
        return out
