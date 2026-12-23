"""
GNN-MARL Baseline Implementation (Phase 2B).

Architecture:
- Observation Encoder + Spatial Interaction GNN (hL_i).
- Dynamic interaction graph based on Euclidean proximity.
- Decentralized actors operating on interaction embeddings hL_i.
- Centralized critic operating on global interaction representations.
- Strictly decoupled from governance graph and graph fusion.
"""

from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from models.actor_critic import ObservationEncoder, DecentralizedActor, CentralizedCritic
from models.gnn_encoders import InteractionGNN
from models.graph_utils import build_interaction_graph
from algorithms.buffer import MultiAgentRolloutBuffer
from algorithms.grad_utils import clip_separated_grad_norms


class GNNMARL:
    """
    GNN-MARL relational baseline.
    """
    def __init__(
        self,
        agent_obs_dims: Dict[str, int],
        agent_act_dims: Dict[str, int],
        latent_dim: int = 64,
        hidden_dim: int = 64,
        comm_radius: float = 0.80,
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
        use_augmented_reward: bool = False,
        lambda_penalty: float = 1.0,
        device: Optional[torch.device] = None
    ):
        self.agent_ids = sorted(list(agent_obs_dims.keys()))
        self.num_agents = len(self.agent_ids)
        self.comm_radius = comm_radius
        self.use_augmented_reward = bool(use_augmented_reward)
        self.lambda_penalty = float(lambda_penalty)
        self.device = device if device is not None else torch.device("cpu")

        self.clip_param = clip_param
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.entropy_coef = entropy_coef
        self.value_loss_coef = value_loss_coef
        self.max_grad_norm = max_grad_norm

        # Encoders
        self.obs_encoder = ObservationEncoder(agent_obs_dims, latent_dim=latent_dim).to(self.device)
        self.interaction_gnn = InteractionGNN(in_features=latent_dim, hidden_dim=hidden_dim, out_dim=hidden_dim).to(self.device)

        # Actor Heads
        self.actors = nn.ModuleDict({
            aid: DecentralizedActor(in_dim=hidden_dim, act_dim=agent_act_dims[aid], hidden_dim=hidden_dim)
            for aid in self.agent_ids
        }).to(self.device)

        # Centralized Critic
        total_critic_dim = self.num_agents * hidden_dim
        self.critic = CentralizedCritic(total_in_dim=total_critic_dim, num_agents=self.num_agents, hidden_dim=128).to(self.device)

        # Optimizers
        actor_params = (
            list(self.obs_encoder.parameters())
            + list(self.interaction_gnn.parameters())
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

    def _encode(
        self,
        obs_dict: Dict[str, Any],
        positions: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute interaction embeddings and centralized critic representation."""
        obs_tensors = {
            k: torch.tensor(v, dtype=torch.float32, device=self.device)
            for k, v in obs_dict.items()
        }
        edge_index, edge_weight = build_interaction_graph(
            positions,
            comm_radius=self.comm_radius,
            device=self.device
        )
        x = self.obs_encoder(obs_tensors)
        h_l = self.interaction_gnn(x, edge_index, edge_weight)
        centralized_rep = h_l.view(-1)
        return h_l, centralized_rep

    def act(
        self,
        obs_dict: Dict[str, np.ndarray],
        positions: Dict[str, np.ndarray],
        deterministic: bool = False
    ) -> Tuple[Dict[str, int], Dict[str, float], np.ndarray, float]:
        """Select actions based on interaction embeddings hL_i."""
        with torch.no_grad():
            h_l, centralized_rep = self._encode(obs_dict, positions)
            values = self.critic(centralized_rep).cpu().numpy()

            actions = {}
            log_probs = {}
            entropies = []

            for i, aid in enumerate(self.agent_ids):
                h_i = h_l[i]
                act_tensor, lp_tensor, ent_tensor = self.actors[aid].get_action(h_i, deterministic=deterministic)
                actions[aid] = int(act_tensor.item())
                log_probs[aid] = float(lp_tensor.item())
                entropies.append(float(ent_tensor.item()))

        mean_entropy = float(np.mean(entropies)) if entropies else 0.0
        return actions, log_probs, values, mean_entropy

    def compute_training_rewards(
        self,
        raw_rewards: Dict[str, float],
        agent_violations: Dict[str, int]
    ) -> Dict[str, float]:
        """Compute common governance training reward when use_augmented_reward=True."""
        if not self.use_augmented_reward:
            return {aid: float(raw_rewards.get(aid, 0.0)) for aid in self.agent_ids}
        return {
            aid: float(raw_rewards.get(aid, 0.0) - self.lambda_penalty * float(agent_violations.get(aid, 0)))
            for aid in self.agent_ids
        }

    def update(self) -> Dict[str, float]:
        """Execute GNN-MARL PPO update on raw environment returns."""
        if len(self.buffer.dones_storage) == 0:
            return {}

        last_obs = self.buffer.obs_storage[-1]
        last_pos = self.buffer.pos_storage[-1]
        with torch.no_grad():
            _, last_cent = self._encode(last_obs, last_pos)
            next_value = self.critic(last_cent).cpu().numpy()

        advantages, returns, _, _ = self.buffer.compute_gae(
            next_value,
            use_augmented_reward=self.use_augmented_reward
        )

        adv_mean = np.mean(advantages)
        adv_std = np.std(advantages) + 1e-8
        norm_advantages = (advantages - adv_mean) / adv_std

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        update_steps = 0
        group_norms = {
            "grad_norm_actor_pre": 0.0,
            "grad_norm_actor_post": 0.0,
            "grad_norm_shared_pre": 0.0,
            "grad_norm_shared_post": 0.0,
            "grad_norm_critic_pre": 0.0,
            "grad_norm_critic_post": 0.0,
        }

        for epoch in range(self.ppo_epochs):
            batches = self.buffer.get_batches(norm_advantages, returns, batch_size=self.batch_size)

            for b in batches:
                batch_obs_list = b["obs"]
                batch_pos_list = b["positions"]
                batch_actions_list = b["actions"]
                batch_old_lp_list = b["old_log_probs"]
                batch_adv = b["advantages"]
                batch_ret = b["returns"]
                B = len(batch_obs_list)

                policy_losses = []
                entropies = []
                value_preds = []

                for step_idx in range(B):
                    step_obs = batch_obs_list[step_idx]
                    step_pos = batch_pos_list[step_idx]

                    h_l, cent_rep = self._encode(step_obs, step_pos)
                    val = self.critic(cent_rep)
                    value_preds.append(val)

                    for i, aid in enumerate(self.agent_ids):
                        h_i = h_l[i]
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

                step_norms = clip_separated_grad_norms(
                    actor_params=self.actors.parameters(),
                    shared_params=list(self.obs_encoder.parameters()) + list(self.interaction_gnn.parameters()),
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
        for k, v in group_norms.items():
            out[k] = v / denom
        return out
