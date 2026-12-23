"""
GNN-Gov-PID-L Baseline — Stage 1 Implementation.

Matched single-graph constrained baseline (closest GS-MARL-style comparator)
using InteractionGNN (PurePyTorchGCNConv) over governance-augmented node states
[o_i || phi_i], decoupled per-agent V^R(s) and V^C(s) in R^N, applicable-agent
cost masking, and the exact same PIDLagrangianController as DGC-GGRL.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from models.actor_critic import ObservationEncoder, DecentralizedActor, CentralizedCritic
from models.gnn_encoders import InteractionGNN
from models.graph_utils import build_interaction_graph
from algorithms.buffer import MultiAgentRolloutBuffer
from algorithms.pid_lagrangian import PIDLagrangianController
from algorithms.dgc_ggrl import _compute_group_l2_norm


class GNNGovPIDL:
    """
    Single-graph governance-augmented GNN-MARL with PID-Lagrangian control and
    decoupled per-agent V^R(s), V^C(s) in R^N.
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
        target_budget: float = 0.03,
        lambda_init: float = 0.0,
        kp: float = 0.5,
        ki: float = 0.05,
        kd: float = 0.1,
        alpha_d: float = 0.2,
        rho_i: float = 1.0,
        lambda_max: float = 20.0,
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
        self.share_actors = bool(share_actors)
        self.device = device if device is not None else torch.device("cpu")

        self.aug_obs_dims = {aid: agent_obs_dims[aid] + self.gov_feat_dim for aid in self.agent_ids}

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

        # Actor-only pathway
        if self.share_actors:
            obs_dims_set = {self.aug_obs_dims[aid] for aid in self.agent_ids}
            act_dims_set = {agent_act_dims[aid] for aid in self.agent_ids}
            if len(obs_dims_set) != 1 or len(act_dims_set) != 1:
                raise ValueError("share_actors=True requires homogeneous obs/act dimensions across agents.")
            self.shared_obs_encoder: Optional[nn.Module] = nn.Sequential(
                nn.Linear(next(iter(obs_dims_set)), latent_dim),
                nn.LayerNorm(latent_dim),
                nn.ReLU(),
            ).to(self.device)
            self.obs_encoder: Optional[ObservationEncoder] = None
            self.shared_actor: Optional[DecentralizedActor] = DecentralizedActor(
                in_dim=hidden_dim, act_dim=next(iter(act_dims_set)), hidden_dim=hidden_dim
            ).to(self.device)
            self.actors: Optional[nn.ModuleDict] = None
        else:
            self.shared_obs_encoder = None
            self.obs_encoder = ObservationEncoder(self.aug_obs_dims, latent_dim=latent_dim).to(self.device)
            self.shared_actor = None
            self.actors = nn.ModuleDict({
                aid: DecentralizedActor(in_dim=hidden_dim, act_dim=agent_act_dims[aid], hidden_dim=hidden_dim)
                for aid in self.agent_ids
            }).to(self.device)

        self.interaction_gnn = InteractionGNN(
            in_features=latent_dim, hidden_dim=hidden_dim, out_dim=hidden_dim
        ).to(self.device)

        # Decoupled per-agent critics
        total_state_dim = sum(self.aug_obs_dims[aid] for aid in self.agent_ids)
        self.reward_critic = CentralizedCritic(
            total_in_dim=total_state_dim, num_agents=self.num_agents, hidden_dim=128
        ).to(self.device)
        self.cost_critic = CentralizedCritic(
            total_in_dim=total_state_dim, num_agents=self.num_agents, hidden_dim=128
        ).to(self.device)

        enc_module = self.shared_obs_encoder if self.shared_obs_encoder is not None else self.obs_encoder
        self._actor_encoder_params = list(enc_module.parameters()) + list(self.interaction_gnn.parameters())
        self._actor_head_params = (
            list(self.shared_actor.parameters())
            if self.shared_actor is not None
            else list(self.actors.parameters())
        )
        self._reward_critic_params = list(self.reward_critic.parameters())
        self._cost_critic_params = list(self.cost_critic.parameters())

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
        return self.shared_actor if self.shared_actor is not None else self.actors[aid]

    def _prepare_augmented_obs(
        self,
        obs_dict: Dict[str, np.ndarray],
        gov_features: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        out = {}
        for aid in sorted(list(obs_dict.keys())):
            base = np.asarray(obs_dict[aid], dtype=np.float32)
            g = (
                np.asarray(gov_features[aid], dtype=np.float32)
                if gov_features is not None and aid in gov_features
                else np.zeros(self.gov_feat_dim, dtype=np.float32)
            )
            out[aid] = np.concatenate([base, g], axis=-1)
        return out

    def _encode(
        self,
        aug_obs: Dict[str, Any],
        positions: Dict[str, Any],
        agent_ids: List[str],
    ) -> torch.Tensor:
        obs_t = {
            k: (aug_obs[k].to(self.device, dtype=torch.float32) if isinstance(aug_obs[k], torch.Tensor)
                else torch.tensor(aug_obs[k], dtype=torch.float32, device=self.device))
            for k in agent_ids
        }
        if self.shared_obs_encoder is not None:
            x = torch.stack([self.shared_obs_encoder(obs_t[k]) for k in agent_ids], dim=0)
        else:
            x = self.obs_encoder(obs_t)
        edges, weights = build_interaction_graph(positions, comm_radius=self.comm_radius, device=self.device)
        return self.interaction_gnn(x, edges, weights)

    def _concat_state(self, aug_obs: Dict[str, Any]) -> torch.Tensor:
        return torch.cat(
            [
                aug_obs[aid].to(self.device, dtype=torch.float32)
                if isinstance(aug_obs[aid], torch.Tensor)
                else torch.tensor(aug_obs[aid], dtype=torch.float32, device=self.device)
                for aid in self.agent_ids
            ],
            dim=-1,
        )

    def act(
        self,
        obs_dict: Dict[str, np.ndarray],
        positions: Dict[str, np.ndarray],
        gov_features: Optional[Dict[str, np.ndarray]] = None,
        deterministic: bool = False,
        compute_values: bool = True,
    ) -> Tuple[Dict[str, int], Dict[str, float], np.ndarray, np.ndarray, float]:
        active_ids = sorted(list(obs_dict.keys()))
        aug_obs = self._prepare_augmented_obs(obs_dict, gov_features)
        with torch.no_grad():
            z = self._encode(aug_obs, positions, active_ids)
            if compute_values:
                s_t = self._concat_state(aug_obs)
                r_vals = self.reward_critic(s_t).cpu().numpy()
                c_vals = self.cost_critic(s_t).cpu().numpy()
            else:
                r_vals = np.zeros(len(active_ids), dtype=np.float32)
                c_vals = np.zeros(len(active_ids), dtype=np.float32)
            actions, log_probs, entropies = {}, {}, []
            for i, aid in enumerate(active_ids):
                act_t, lp_t, ent_t = self._get_actor(aid).get_action(z[i], deterministic=deterministic)
                actions[aid] = int(act_t.item())
                log_probs[aid] = float(lp_t.item())
                entropies.append(float(ent_t.item()))
        return actions, log_probs, r_vals, c_vals, float(np.mean(entropies)) if entropies else 0.0

    def update(self) -> Dict[str, float]:
        if len(self.buffer.dones_storage) == 0:
            return {}

        last_s = self._concat_state(self.buffer.obs_storage[-1])
        with torch.no_grad():
            next_r_val = self.reward_critic(last_s).cpu().numpy()
            next_c_val = self.cost_critic(last_s).cpu().numpy()

        rew_adv, rew_ret, cost_adv, cost_ret = self.buffer.compute_gae(
            next_value=next_r_val,
            use_augmented_reward=False,
            next_cost_value=next_c_val,
        )

        empirical_cost = self.buffer.compute_discounted_masked_cost(gamma=self.gamma)
        pid_diag = self.pid_controller.update(empirical_cost)
        lam = pid_diag["lambda_val"]

        net_adv = rew_adv - lam * cost_adv
        norm_adv = (net_adv - float(np.mean(net_adv))) / (float(np.std(net_adv)) + 1e-8)

        total_actor_loss = 0.0
        total_r_loss = 0.0
        total_c_loss = 0.0
        total_ent = 0.0
        steps = 0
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
            for b in self.buffer.get_batches(norm_adv, rew_ret, batch_size=self.batch_size):
                batch_obs = b["obs"]
                batch_pos = b["positions"]
                batch_act = b["actions"]
                batch_lp = b["old_log_probs"]
                batch_adv = b["advantages"]
                batch_r_ret = b["returns"]
                batch_c_ret = torch.tensor(cost_ret[b["indices"]], dtype=torch.float32, device=self.device)

                pol_losses, ents, states = [], [], []
                for idx in range(len(batch_obs)):
                    z = self._encode(batch_obs[idx], batch_pos[idx], self.agent_ids)
                    states.append(self._concat_state(batch_obs[idx]))
                    for i, aid in enumerate(self.agent_ids):
                        act_i = torch.tensor(batch_act[idx][aid], dtype=torch.long, device=self.device)
                        old_lp_i = torch.tensor(batch_lp[idx][aid], dtype=torch.float32, device=self.device)
                        new_lp, ent = self._get_actor(aid).evaluate_action(z[i], act_i)
                        ratio = torch.exp(new_lp - old_lp_i)
                        adv_i = batch_adv[idx, i]
                        pol_losses.append(
                            -torch.min(
                                ratio * adv_i,
                                torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_i,
                            )
                        )
                        ents.append(ent)

                stacked_s = torch.stack(states, dim=0)

                actor_loss = torch.stack(pol_losses).mean()
                mean_ent = torch.stack(ents).mean()
                self.actor_optimizer.zero_grad()
                (actor_loss - self.entropy_coef * mean_ent).backward()
                a_pre = float(nn.utils.clip_grad_norm_(self._actor_head_params, self.max_grad_norm).item())
                a_post = _compute_group_l2_norm(self._actor_head_params)
                e_pre = float(nn.utils.clip_grad_norm_(self._actor_encoder_params, self.max_grad_norm).item())
                e_post = _compute_group_l2_norm(self._actor_encoder_params)
                self.actor_optimizer.step()

                r_loss = self.value_loss_coef * nn.functional.mse_loss(self.reward_critic(stacked_s), batch_r_ret)
                self.reward_critic_optimizer.zero_grad()
                r_loss.backward()
                r_pre = float(nn.utils.clip_grad_norm_(self._reward_critic_params, self.max_grad_norm).item())
                r_post = _compute_group_l2_norm(self._reward_critic_params)
                self.reward_critic_optimizer.step()

                c_loss = self.cost_value_loss_coef * nn.functional.mse_loss(self.cost_critic(stacked_s), batch_c_ret)
                self.cost_critic_optimizer.zero_grad()
                c_loss.backward()
                c_pre = float(nn.utils.clip_grad_norm_(self._cost_critic_params, self.max_grad_norm).item())
                c_post = _compute_group_l2_norm(self._cost_critic_params)
                self.cost_critic_optimizer.step()

                total_actor_loss += float(actor_loss.item())
                total_r_loss += float(r_loss.item())
                total_c_loss += float(c_loss.item())
                total_ent += float(mean_ent.item())
                grad_accum["grad_norm_actor_pre"] += a_pre
                grad_accum["grad_norm_actor_post"] += a_post
                grad_accum["grad_norm_shared_pre"] += e_pre
                grad_accum["grad_norm_shared_post"] += e_post
                grad_accum["grad_norm_reward_critic_pre"] += r_pre
                grad_accum["grad_norm_reward_critic_post"] += r_post
                grad_accum["grad_norm_cost_critic_pre"] += c_pre
                grad_accum["grad_norm_cost_critic_post"] += c_post
                steps += 1

        self.buffer.clear()
        denom = max(steps, 1)
        out = {
            "actor_loss": total_actor_loss / denom,
            "critic_loss": (total_r_loss + total_c_loss) / denom,
            "reward_critic_loss": total_r_loss / denom,
            "cost_critic_loss": total_c_loss / denom,
            "entropy": total_ent / denom,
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
