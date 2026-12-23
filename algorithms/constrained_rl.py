"""
Constrained Reinforcement Learning (Lagrangian PPO) Baseline (Phase 2B).

Formulation:
- Constrained Markov Decision Process (CMDP):
    max_pi E[R]  s.t.  J_C(pi) <= d_budget
- Lagrangian Relaxation:
    L(pi, lambda) = E[R] - lambda * (J_C(pi) - d_budget)
- Dual Ascent Update:
    lambda <- max(0.0, lambda + alpha_dual * (bar_C - d_budget))
- Effective Advantage:
    A_net = A_reward - lambda * A_cost
- Non-applicable environments (Adversary, Reference) report N/A.
"""

from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from models.actor_critic import ObservationEncoder, DecentralizedActor, CentralizedCritic
from algorithms.buffer import MultiAgentRolloutBuffer


class ConstrainedPPO:
    """
    Constrained PPO with learnable Lagrangian dual multiplier.
    """
    def __init__(
        self,
        agent_obs_dims: Dict[str, int],
        agent_act_dims: Dict[str, int],
        latent_dim: int = 64,
        hidden_dim: int = 64,
        cost_budget: float = 0.05,
        initial_lambda: float = 1.0,
        lr_actor: float = 5e-4,
        lr_critic: float = 1e-3,
        lr_dual: float = 0.05,
        clip_param: float = 0.2,
        ppo_epochs: int = 4,
        batch_size: int = 32,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        is_applicable: bool = True,
        device: Optional[torch.device] = None
    ):
        self.agent_ids = sorted(list(agent_obs_dims.keys()))
        self.num_agents = len(self.agent_ids)
        self.cost_budget = float(cost_budget)
        self.lr_dual = float(lr_dual)
        self.is_applicable = bool(is_applicable)
        self.device = device if device is not None else torch.device("cpu")

        # Lagrangian Multiplier
        self.lagrange_multiplier = float(initial_lambda) if self.is_applicable else 0.0

        self.clip_param = clip_param
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

        # Encoders and Actor Heads
        self.obs_encoder = ObservationEncoder(agent_obs_dims, latent_dim=latent_dim).to(self.device)
        self.actors = nn.ModuleDict({
            aid: DecentralizedActor(in_dim=latent_dim, act_dim=agent_act_dims[aid], hidden_dim=hidden_dim)
            for aid in self.agent_ids
        }).to(self.device)

        # Dual Critics: Reward Critic and Cost Critic
        total_critic_dim = self.num_agents * latent_dim
        self.reward_critic = CentralizedCritic(total_in_dim=total_critic_dim, num_agents=self.num_agents, hidden_dim=128).to(self.device)
        self.cost_critic = CentralizedCritic(total_in_dim=total_critic_dim, num_agents=self.num_agents, hidden_dim=128).to(self.device)

        # Optimizers
        actor_params = list(self.obs_encoder.parameters()) + list(self.actors.parameters())
        self.actor_optimizer = optim.Adam(actor_params, lr=lr_actor)
        critic_params = list(self.reward_critic.parameters()) + list(self.cost_critic.parameters())
        self.critic_optimizer = optim.Adam(critic_params, lr=lr_critic)

        # Buffer
        self.buffer = MultiAgentRolloutBuffer(
            buffer_size=128,
            agent_ids=self.agent_ids,
            gamma=gamma,
            gae_lambda=gae_lambda,
            device=self.device
        )

    def act(
        self,
        obs_dict: Dict[str, np.ndarray],
        deterministic: bool = False
    ) -> Tuple[Dict[str, int], Dict[str, float], np.ndarray, np.ndarray, float]:
        """
        Act and return policy decisions alongside reward value and cost value predictions.
        """
        obs_tensors = {
            k: torch.tensor(v, dtype=torch.float32, device=self.device)
            for k, v in obs_dict.items()
        }

        with torch.no_grad():
            latent_matrix = self.obs_encoder(obs_tensors)
            centralized_state = latent_matrix.view(-1)

            reward_values = self.reward_critic(centralized_state).cpu().numpy()
            cost_values = self.cost_critic(centralized_state).cpu().numpy()

            actions = {}
            log_probs = {}
            entropies = []

            for i, aid in enumerate(self.agent_ids):
                h_i = latent_matrix[i]
                act_tensor, lp_tensor, ent_tensor = self.actors[aid].get_action(h_i, deterministic=deterministic)
                actions[aid] = int(act_tensor.item())
                log_probs[aid] = float(lp_tensor.item())
                entropies.append(float(ent_tensor.item()))

        mean_entropy = float(np.mean(entropies)) if entropies else 0.0
        return actions, log_probs, reward_values, cost_values, mean_entropy

    def update(self) -> Dict[str, float]:
        """
        Execute Lagrangian PPO update with dual ascent on lambda.
        """
        if len(self.buffer.dones_storage) == 0:
            return {}

        last_obs = self.buffer.obs_storage[-1]
        with torch.no_grad():
            last_tensors = {
                k: torch.tensor(v, dtype=torch.float32, device=self.device)
                for k, v in last_obs.items()
            }
            last_latents = self.obs_encoder(last_tensors).view(-1)
            next_reward_val = self.reward_critic(last_latents).cpu().numpy()
            next_cost_val = self.cost_critic(last_latents).cpu().numpy()

        rew_advantages, rew_returns, cost_advantages, cost_returns = self.buffer.compute_gae(
            next_value=next_reward_val,
            use_augmented_reward=False,
            next_cost_value=next_cost_val
        )

        # Dual Ascent update on multiplier lambda
        if self.is_applicable and cost_advantages is not None:
            # Mean constraint cost across all agents and rollout steps
            all_costs = [
                list(c_dict.values()) for c_dict in self.buffer.cost_storage
            ]
            mean_empirical_cost = float(np.mean(all_costs)) if all_costs else 0.0
            # Dual update: lambda <- max(0, lambda + lr_dual * (mean_cost - cost_budget))
            dual_step = self.lr_dual * (mean_empirical_cost - self.cost_budget)
            self.lagrange_multiplier = float(np.clip(self.lagrange_multiplier + dual_step, 0.0, 50.0))
        else:
            mean_empirical_cost = 0.0
            self.lagrange_multiplier = 0.0

        # Combine advantages: A_net = A_reward - lambda * A_cost
        if self.is_applicable and cost_advantages is not None:
            net_advantages = rew_advantages - self.lagrange_multiplier * cost_advantages
        else:
            net_advantages = rew_advantages

        # Normalize advantages
        adv_mean = np.mean(net_advantages)
        adv_std = np.std(net_advantages) + 1e-8
        norm_advantages = (net_advantages - adv_mean) / adv_std

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        update_steps = 0

        for epoch in range(self.ppo_epochs):
            batches = self.buffer.get_batches(norm_advantages, rew_returns, batch_size=self.batch_size)

            for b in batches:
                batch_obs_list = b["obs"]
                batch_actions_list = b["actions"]
                batch_old_lp_list = b["old_log_probs"]
                batch_adv = b["advantages"]
                batch_rew_ret = b["returns"]
                batch_indices = b["indices"]
                batch_cost_ret = torch.tensor(cost_returns[batch_indices], dtype=torch.float32, device=self.device)
                B = len(batch_obs_list)

                policy_losses = []
                entropies = []
                rew_val_preds = []
                cost_val_preds = []

                for step_idx in range(B):
                    step_obs = batch_obs_list[step_idx]
                    step_tensors = {
                        k: torch.tensor(v, dtype=torch.float32, device=self.device)
                        for k, v in step_obs.items()
                    }
                    latent_matrix = self.obs_encoder(step_tensors)
                    cent_state = latent_matrix.view(-1)

                    r_val = self.reward_critic(cent_state)
                    c_val = self.cost_critic(cent_state)
                    rew_val_preds.append(r_val)
                    cost_val_preds.append(c_val)

                    for i, aid in enumerate(self.agent_ids):
                        h_i = latent_matrix[i]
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

                # Critic losses
                stacked_rew_val = torch.stack(rew_val_preds, dim=0)
                stacked_cost_val = torch.stack(cost_val_preds, dim=0)
                critic_loss = (
                    nn.functional.mse_loss(stacked_rew_val, batch_rew_ret)
                    + nn.functional.mse_loss(stacked_cost_val, batch_cost_ret)
                )

                actor_loss = torch.stack(policy_losses).mean()
                mean_ent = torch.stack(entropies).mean()
                total_loss = actor_loss - self.entropy_coef * mean_ent

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()

                total_loss.backward(retain_graph=True)
                critic_loss.backward()

                nn.utils.clip_grad_norm_(
                    list(self.obs_encoder.parameters()) + list(self.actors.parameters()),
                    self.max_grad_norm
                )
                nn.utils.clip_grad_norm_(
                    list(self.reward_critic.parameters()) + list(self.cost_critic.parameters()),
                    self.max_grad_norm
                )

                self.actor_optimizer.step()
                self.critic_optimizer.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                update_steps += 1

        self.buffer.clear()

        return {
            "actor_loss": total_actor_loss / max(update_steps, 1),
            "critic_loss": total_critic_loss / max(update_steps, 1),
            "lagrange_multiplier": self.lagrange_multiplier,
            "mean_cost": mean_empirical_cost
        }
