"""
Governance Graph Reinforcement Learning (GGRL) Framework (Phase 2B).

Architecture:
1. Interaction Graph: Dynamic spatial proximity graph.
2. Governance Graph: Dynamic trust/reputation graph from individual ledger.
3. Dual GNN Encoders: InteractionGNN (hL_i) and GovernanceGNN (hG_i).
4. Graph Fusion Layer:
     hF_i = sigma(WF [hL_i || hG_i] + bF)
5. Policy & Value Heads:
   - Decentralized Actor: pi_i(a_i | hF_i)
   - Centralized Critic: V(s) over concatenated [hF_1, ..., hF_N]
6. Non-Redundant Augmented Reward:
     R_aug,i = R_raw,i - lambda * c_i,t + delta * Rep_i,t + beta * H(pi_i)
7. Individual Reputation Updates: Attributed directly to violating agents.
"""

from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from models.actor_critic import ObservationEncoder, DecentralizedActor, CentralizedCritic
from models.gnn_encoders import InteractionGNN, GovernanceGNN
from models.graph_fusion import GraphFusion
from models.graph_utils import build_interaction_graph
from governance.reputation import ReputationLedger
from governance.metrics import RewardAccounting
from algorithms.buffer import MultiAgentRolloutBuffer
from algorithms.grad_utils import clip_separated_grad_norms


class GGRL:
    """
    Complete GGRL Algorithm.
    """
    def __init__(
        self,
        agent_obs_dims: Dict[str, int],
        agent_act_dims: Dict[str, int],
        latent_dim: int = 64,
        hidden_dim: int = 64,
        comm_radius: float = 0.80,
        lambda_penalty: float = 1.0,
        delta_rep: float = 0.10,
        beta_entropy: float = 0.10,
        lr_actor: float = 5e-4,
        lr_critic: float = 1e-3,
        clip_param: float = 0.2,
        ppo_epochs: int = 4,
        batch_size: int = 32,
        entropy_coef: float = 0.01,
        value_loss_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: Optional[torch.device] = None
    ):
        self.agent_ids = sorted(list(agent_obs_dims.keys()))
        self.num_agents = len(self.agent_ids)
        self.comm_radius = comm_radius
        self.device = device if device is not None else torch.device("cpu")

        # Reward Augmentation Hyperparameters
        self.lambda_penalty = float(lambda_penalty)
        self.delta_rep = float(delta_rep)
        self.beta_entropy = float(beta_entropy)

        self.clip_param = clip_param
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.entropy_coef = entropy_coef
        self.value_loss_coef = float(value_loss_coef)
        self.max_grad_norm = max_grad_norm

        # Encoders & GNNs
        self.obs_encoder = ObservationEncoder(agent_obs_dims, latent_dim=latent_dim).to(self.device)
        self.interaction_gnn = InteractionGNN(in_features=latent_dim, hidden_dim=hidden_dim, out_dim=hidden_dim).to(self.device)
        self.governance_gnn = GovernanceGNN(in_features=latent_dim, hidden_dim=hidden_dim, out_dim=hidden_dim).to(self.device)

        # Graph Fusion Module: hF = sigma(WF [hL || hG] + bF)
        self.fusion = GraphFusion(interaction_dim=hidden_dim, governance_dim=hidden_dim, out_dim=hidden_dim).to(self.device)

        # Governance Node Feature Projection: projects 4-dim governance node state to latent_dim
        self.gov_encoder = nn.Linear(4, latent_dim).to(self.device)
        self.governance_manager = None  # Optional GovernanceManager instance
        self.enable_blockchain = True   # Blockchain subsystem ablation toggle
        self.blockchain_client = None   # Optional BlockchainReputationClient for audit recording
        self.blockchain_tx_count = 0
        self.blockchain_commit_ms = 0.0

        # Decentralized Actors taking local fused embedding hF_i
        self.actors = nn.ModuleDict({
            aid: DecentralizedActor(in_dim=hidden_dim, act_dim=agent_act_dims[aid], hidden_dim=hidden_dim)
            for aid in self.agent_ids
        }).to(self.device)

        # Centralized Critic taking concatenated fused representations
        total_critic_dim = self.num_agents * hidden_dim
        self.critic = CentralizedCritic(total_in_dim=total_critic_dim, num_agents=self.num_agents, hidden_dim=128).to(self.device)

        # Reputation Ledger
        self.reputation_ledger = ReputationLedger(
            agents=self.agent_ids,
            initial_reputation=1.0,
            penalty=0.10,
            reward_bonus=0.02
        )
        self.reward_accounting = RewardAccounting()

        # Optimizers (Gradients propagate through Actors, Critic, Fusion, and both GNNs)
        actor_params = (
            list(self.obs_encoder.parameters())
            + list(self.interaction_gnn.parameters())
            + list(self.governance_gnn.parameters())
            + list(self.gov_encoder.parameters())
            + list(self.fusion.parameters())
            + list(self.actors.parameters())
        )
        self.actor_optimizer = optim.Adam(actor_params, lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # Buffer
        self.buffer = MultiAgentRolloutBuffer(
            buffer_size=128,
            agent_ids=self.agent_ids,
            gamma=gamma,
            gae_lambda=gae_lambda,
            device=self.device
        )

    def _encode_and_fuse(
        self,
        obs_dict: Dict[str, Any],
        positions: Dict[str, Any],
        gov_manager: Optional[Any] = None,
        gov_node_feats: Optional[Any] = None,
        gov_edges: Optional[Any] = None,
        gov_weights: Optional[Any] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass through interaction GNN, governance GNN, and graph fusion.

        Returns:
            h_f: Fused representations of shape (N, hidden_dim)
            centralized_rep: Flattened representation of shape (N * hidden_dim,)
        """
        obs_tensors = {
            k: torch.tensor(v, dtype=torch.float32, device=self.device)
            for k, v in obs_dict.items()
        }

        # 1. Spatial interaction graph
        inter_edges, inter_weights = build_interaction_graph(
            positions,
            comm_radius=self.comm_radius,
            device=self.device
        )

        active_mgr = gov_manager if gov_manager is not None else self.governance_manager

        # 2. Governance reputation graph & node encoding (stored temporal snapshot takes priority)
        if gov_edges is not None and gov_weights is not None:
            if not isinstance(gov_edges, torch.Tensor):
                gov_edges = torch.tensor(gov_edges, dtype=torch.long, device=self.device)
            else:
                gov_edges = gov_edges.to(self.device)
            if not isinstance(gov_weights, torch.Tensor):
                gov_weights = torch.tensor(gov_weights, dtype=torch.float32, device=self.device)
            else:
                gov_weights = gov_weights.to(self.device)
            if gov_node_feats is not None:
                if not isinstance(gov_node_feats, torch.Tensor):
                    gov_node_feats = torch.tensor(gov_node_feats, dtype=torch.float32, device=self.device)
                else:
                    gov_node_feats = gov_node_feats.to(self.device)
                x_g = self.gov_encoder(gov_node_feats)
            else:
                x_g = None
        elif active_mgr is not None:
            from governance.governance_graph import build_governance_graph
            gov_node_feats_t, gov_edges, gov_weights = build_governance_graph(active_mgr, device=self.device)
            x_g = self.gov_encoder(gov_node_feats_t)  # (N, latent_dim)
        else:
            gov_edges, gov_weights = self.reputation_ledger.build_governance_graph(device=self.device)
            x_g = None

        # 3. Observation projection
        x = self.obs_encoder(obs_tensors)  # (N, latent_dim)

        # 4. GNN Encodings
        h_l = self.interaction_gnn(x, inter_edges, inter_weights)  # (N, hidden_dim)
        if x_g is not None:
            h_g = self.governance_gnn(x_g, gov_edges, gov_weights)  # (N, hidden_dim)
        else:
            h_g = self.governance_gnn(x, gov_edges, gov_weights)    # (N, hidden_dim)

        # 5. Graph Fusion: hF = sigma(WF [hL || hG] + bF)
        h_f = self.fusion(h_l, h_g)  # (N, hidden_dim)

        centralized_rep = h_f.view(-1)  # (N * hidden_dim,)
        return h_f, centralized_rep

    def act(
        self,
        obs_dict: Dict[str, np.ndarray],
        positions: Dict[str, np.ndarray],
        deterministic: bool = False,
        gov_manager: Optional[Any] = None
    ) -> Tuple[Dict[str, int], Dict[str, float], np.ndarray, float]:
        """Select actions using the fused local representation hF_i."""
        with torch.no_grad():
            h_f, centralized_rep = self._encode_and_fuse(obs_dict, positions, gov_manager=gov_manager)
            values = self.critic(centralized_rep).cpu().numpy()

            actions = {}
            log_probs = {}
            entropies = []

            for i, aid in enumerate(self.agent_ids):
                h_i = h_f[i]
                act_tensor, lp_tensor, ent_tensor = self.actors[aid].get_action(h_i, deterministic=deterministic)
                actions[aid] = int(act_tensor.item())
                log_probs[aid] = float(lp_tensor.item())
                entropies.append(float(ent_tensor.item()))

        mean_entropy = float(np.mean(entropies)) if entropies else 0.0
        return actions, log_probs, values, mean_entropy

    def compute_training_rewards(
        self,
        raw_rewards: Dict[str, float],
        agent_violations: Dict[str, int],
        is_applicable: bool = True
    ) -> Dict[str, float]:
        """
        Common governance training reward objective matching MAPPO-Gov and GNN-Gov:
            R_train,i = R_env,i - lambda_v * violation_i
        """
        return {
            aid: float(
                raw_rewards.get(aid, 0.0)
                - (self.lambda_penalty * float(agent_violations.get(aid, 0)) if is_applicable else 0.0)
            )
            for aid in self.agent_ids
        }

    def attach_blockchain_client(self, client: Optional[Any]):
        """Attach a BlockchainReputationClient for audit-only ledger recording."""
        self.blockchain_client = client

    def record_governance_audit(
        self,
        agent_violations: Dict[str, int],
        is_applicable: bool = True
    ) -> Optional[Dict[str, float]]:
        """
        Execute audit-only blockchain recording when enable_blockchain=True and client is attached.
        Does not alter policy gradients or training rewards.
        """
        if not self.enable_blockchain or self.blockchain_client is None:
            return None
        import time as _time
        t0 = _time.perf_counter()
        reps = self.blockchain_client.update_reputation(agent_violations, is_applicable=is_applicable)
        self.blockchain_commit_ms += (_time.perf_counter() - t0) * 1000.0
        self.blockchain_tx_count += 1
        return reps

    def compute_step_augmented_rewards(
        self,
        raw_rewards: Dict[str, float],
        agent_violations: Dict[str, int],
        policy_entropies: Dict[str, float],
        is_applicable: bool = True
    ) -> Dict[str, float]:
        """
        Compute non-redundant augmented step rewards:
            R_aug,i = R_raw,i - lambda * c_i,t + delta * Rep_i,t + beta * H(pi_i)
        """
        aug_rewards = {}
        for aid in self.agent_ids:
            raw_r = raw_rewards.get(aid, 0.0)
            viol_c = float(agent_violations.get(aid, 0)) if is_applicable else 0.0
            rep_val = self.reputation_ledger.reputations.get(aid, 1.0)
            ent_val = policy_entropies.get(aid, 0.0)

            # R_aug = R_raw - lambda * c + delta * Rep + beta * H(pi)
            penalty_term = self.lambda_penalty * viol_c
            rep_term = self.delta_rep * rep_val
            ent_term = self.beta_entropy * ent_val
            r_aug = raw_r - penalty_term + rep_term + ent_term
            aug_rewards[aid] = float(r_aug)

        return aug_rewards

    def update_reputation(
        self,
        agent_violations: Dict[str, int],
        is_applicable: bool = True
    ):
        """Update individual reputations based on attributed violations."""
        self.reputation_ledger.update_reputation(agent_violations, is_applicable=is_applicable)

    def update(self) -> Dict[str, float]:
        """
        Execute GGRL PPO update with GAE on augmented returns.
        Gradients propagate end-to-end through Actor, Critic, Fusion, and both GNNs.
        """
        if len(self.buffer.dones_storage) == 0:
            return {}

        last_obs = self.buffer.obs_storage[-1]
        last_pos = self.buffer.pos_storage[-1]
        last_gov_feats = self.buffer.gov_node_feats_storage[-1] if self.buffer.gov_node_feats_storage else None
        last_gov_edges = self.buffer.gov_edge_index_storage[-1] if self.buffer.gov_edge_index_storage else None
        last_gov_weights = self.buffer.gov_edge_weight_storage[-1] if self.buffer.gov_edge_weight_storage else None
        with torch.no_grad():
            _, last_cent = self._encode_and_fuse(
                last_obs,
                last_pos,
                gov_manager=self.governance_manager,
                gov_node_feats=last_gov_feats,
                gov_edges=last_gov_edges,
                gov_weights=last_gov_weights
            )
            next_value = self.critic(last_cent).cpu().numpy()

        advantages, returns, _, _ = self.buffer.compute_gae(
            next_value,
            use_augmented_reward=True
        )

        adv_mean = np.mean(advantages)
        adv_std = np.std(advantages) + 1e-8
        norm_advantages = (advantages - adv_mean) / adv_std

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        update_steps = 0
        grad_norms = {
            "obs_encoder": 0.0,
            "interaction_gnn": 0.0,
            "gov_encoder": 0.0,
            "governance_gnn": 0.0,
            "fusion": 0.0,
            "actors": 0.0,
            "critic": 0.0
        }
        group_norms = {
            "grad_norm_actor_pre": 0.0,
            "grad_norm_actor_post": 0.0,
            "grad_norm_shared_pre": 0.0,
            "grad_norm_shared_post": 0.0,
            "grad_norm_critic_pre": 0.0,
            "grad_norm_critic_post": 0.0,
        }

        def _module_grad_norm(module: nn.Module) -> float:
            sq_sum = 0.0
            for p in module.parameters():
                if p.grad is not None:
                    sq_sum += float(p.grad.detach().data.norm(2).item() ** 2)
            return float(sq_sum ** 0.5)

        for epoch in range(self.ppo_epochs):
            batches = self.buffer.get_batches(norm_advantages, returns, batch_size=self.batch_size)

            for b in batches:
                batch_obs_list = b["obs"]
                batch_pos_list = b["positions"]
                batch_actions_list = b["actions"]
                batch_old_lp_list = b["old_log_probs"]
                batch_adv = b["advantages"]
                batch_ret = b["returns"]
                batch_gov_feats = b["gov_node_feats"]
                batch_gov_edges = b["gov_edge_index"]
                batch_gov_weights = b["gov_edge_weight"]
                B = len(batch_obs_list)

                policy_losses = []
                entropies = []
                value_preds = []

                for step_idx in range(B):
                    step_obs = batch_obs_list[step_idx]
                    step_pos = batch_pos_list[step_idx]

                    # End-to-end forward pass through dual GNNs and fusion using exact stored step graph
                    h_f, cent_rep = self._encode_and_fuse(
                        step_obs,
                        step_pos,
                        gov_manager=self.governance_manager,
                        gov_node_feats=batch_gov_feats[step_idx],
                        gov_edges=batch_gov_edges[step_idx],
                        gov_weights=batch_gov_weights[step_idx]
                    )
                    val = self.critic(cent_rep)
                    value_preds.append(val)

                    for i, aid in enumerate(self.agent_ids):
                        h_i = h_f[i]
                        action_i = torch.tensor(batch_actions_list[step_idx][aid], dtype=torch.long, device=self.device)
                        old_lp_i = torch.tensor(batch_old_lp_list[step_idx][aid], dtype=torch.float32, device=self.device)

                        new_lp, ent = self.actors[aid].evaluate_action(h_i, action_i)
                        ratio = torch.exp(new_lp - old_lp_i)

                        adv_i = batch_adv[step_idx, i]
                        surr1 = ratio * adv_i
                        surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_i
                        policy_loss_i = -torch.min(surr1, surr2)

                        policy_losses.append(policy_loss_i)
                        entropies.append(ent)

                stacked_values = torch.stack(value_preds, dim=0)
                critic_loss = self.value_loss_coef * nn.functional.mse_loss(stacked_values, batch_ret)

                actor_loss = torch.stack(policy_losses).mean()
                mean_ent = torch.stack(entropies).mean()
                total_loss = actor_loss - self.entropy_coef * mean_ent

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()

                total_loss.backward(retain_graph=True)
                critic_loss.backward()

                grad_norms["obs_encoder"] += _module_grad_norm(self.obs_encoder)
                grad_norms["interaction_gnn"] += _module_grad_norm(self.interaction_gnn)
                grad_norms["gov_encoder"] += _module_grad_norm(self.gov_encoder)
                grad_norms["governance_gnn"] += _module_grad_norm(self.governance_gnn)
                grad_norms["fusion"] += _module_grad_norm(self.fusion)
                grad_norms["actors"] += _module_grad_norm(self.actors)
                grad_norms["critic"] += _module_grad_norm(self.critic)

                step_norms = clip_separated_grad_norms(
                    actor_params=self.actors.parameters(),
                    shared_params=(
                        list(self.obs_encoder.parameters())
                        + list(self.interaction_gnn.parameters())
                        + list(self.gov_encoder.parameters())
                        + list(self.governance_gnn.parameters())
                        + list(self.fusion.parameters())
                    ),
                    critic_params=self.critic.parameters(),
                    max_grad_norm=self.max_grad_norm,
                )
                for k, v in step_norms.items():
                    group_norms[k] += v

                self.actor_optimizer.step()
                self.critic_optimizer.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += mean_ent.item()
                update_steps += 1

        self.buffer.clear()

        denom = max(update_steps, 1)
        out = {
            "actor_loss": total_actor_loss / denom,
            "critic_loss": total_critic_loss / denom,
            "entropy": total_entropy / denom,
        }
        for k, v in grad_norms.items():
            out[f"grad_norm_{k}"] = v / denom
        for k, v in group_norms.items():
            out[k] = v / denom
        return out
