"""
Multi-Agent Rollout Buffer with GAE (Phase 2B).

Stores transitions across rollout steps and computes Generalized Advantage
Estimation (GAE) for multi-epoch PPO minibatch optimization.
"""

from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import torch


class MultiAgentRolloutBuffer:
    """
    Rollout storage for multi-agent trajectories.
    """
    def __init__(
        self,
        buffer_size: int,
        agent_ids: List[str],
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: Optional[torch.device] = None
    ):
        self.buffer_size = buffer_size
        self.agent_ids = sorted(list(agent_ids))
        self.num_agents = len(self.agent_ids)
        self.id_to_idx = {aid: idx for idx, aid in enumerate(self.agent_ids)}
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device if device is not None else torch.device("cpu")

        self.clear()

    def clear(self):
        """Reset buffer storage."""
        self.step_idx = 0
        self.obs_storage: List[Dict[str, np.ndarray]] = []
        self.pos_storage: List[Dict[str, np.ndarray]] = []
        self.actions_storage: List[Dict[str, int]] = []
        self.log_probs_storage: List[Dict[str, float]] = []
        self.raw_rewards_storage: List[Dict[str, float]] = []
        self.aug_rewards_storage: List[Dict[str, float]] = []
        self.cost_storage: List[Dict[str, float]] = []
        self.values_storage: List[np.ndarray] = []  # shape (num_agents,)
        self.cost_values_storage: List[np.ndarray] = []  # shape (num_agents,)
        self.dones_storage: List[bool] = []
        # Per-timestep temporal governance graph & applicability mask storage
        self.gov_node_feats_storage: List[Optional[np.ndarray]] = []
        self.gov_edge_index_storage: List[Optional[np.ndarray]] = []
        self.gov_edge_weight_storage: List[Optional[np.ndarray]] = []
        self.applicable_masks_storage: List[Dict[str, float]] = []

    def insert(
        self,
        obs_dict: Dict[str, np.ndarray],
        positions: Dict[str, np.ndarray],
        actions: Dict[str, int],
        log_probs: Dict[str, float],
        raw_rewards: Dict[str, float],
        aug_rewards: Dict[str, float],
        values: np.ndarray,
        done: bool,
        costs: Optional[Dict[str, float]] = None,
        cost_values: Optional[np.ndarray] = None,
        gov_node_feats: Optional[Union[np.ndarray, torch.Tensor]] = None,
        gov_edge_index: Optional[Union[np.ndarray, torch.Tensor]] = None,
        gov_edge_weight: Optional[Union[np.ndarray, torch.Tensor]] = None,
        applicable_masks: Optional[Dict[str, float]] = None,
    ):
        """Append a single transition step to the buffer."""
        self.obs_storage.append({k: np.array(v, dtype=np.float32) for k, v in obs_dict.items()})
        self.pos_storage.append({k: np.array(v, dtype=np.float32) for k, v in positions.items()})
        self.actions_storage.append(actions.copy())
        self.log_probs_storage.append(log_probs.copy())
        self.raw_rewards_storage.append(raw_rewards.copy())
        self.aug_rewards_storage.append(aug_rewards.copy())
        self.values_storage.append(np.array(values, dtype=np.float32))
        self.dones_storage.append(bool(done))

        zero_costs = {aid: 0.0 for aid in self.agent_ids}
        self.cost_storage.append(costs.copy() if costs is not None else zero_costs)
        self.cost_values_storage.append(
            np.array(cost_values, dtype=np.float32)
            if cost_values is not None
            else np.zeros(self.num_agents, dtype=np.float32)
        )

        def _to_np(val, dtype):
            if val is None:
                return None
            if isinstance(val, torch.Tensor):
                return val.detach().cpu().numpy().astype(dtype, copy=True)
            return np.array(val, dtype=dtype, copy=True)

        self.gov_node_feats_storage.append(_to_np(gov_node_feats, np.float32))
        self.gov_edge_index_storage.append(_to_np(gov_edge_index, np.int64))
        self.gov_edge_weight_storage.append(_to_np(gov_edge_weight, np.float32))
        default_masks = {aid: 1.0 for aid in self.agent_ids}
        self.applicable_masks_storage.append(
            {aid: float(applicable_masks.get(aid, 0.0)) for aid in self.agent_ids}
            if applicable_masks is not None
            else default_masks
        )

        self.step_idx += 1

    def validate_gov_snapshots(self) -> None:
        """Raise ValueError if any rollout step is missing its governance graph snapshot."""
        for t in range(len(self.dones_storage)):
            if (
                self.gov_node_feats_storage[t] is None
                or self.gov_edge_index_storage[t] is None
                or self.gov_edge_weight_storage[t] is None
            ):
                raise ValueError(
                    f"Missing governance graph snapshot at rollout step {t}. "
                    "DGC-GGRL forbids falling back to live governance_manager state during PPO updates."
                )

    def compute_discounted_masked_cost(self, gamma: Optional[float] = None) -> float:
        """
        Compute discounted violation probability per applicable agent-step:
            J_C^disc = sum_{e,t} gamma^t sum_i c_{i,t} / max(1, sum_{e,t} gamma^t sum_i m_{i,t})
        Resets discount exponent at episode boundaries (done=True).
        Costs c_{i,t} must already be masked (c_{i,t} = m_{i,t} * v_{i,t}).
        """
        g = self.gamma if gamma is None else float(gamma)
        t_steps = len(self.dones_storage)
        if t_steps == 0:
            return 0.0

        num = 0.0
        den = 0.0
        disc = 1.0
        for t in range(t_steps):
            step_cost = sum(float(self.cost_storage[t].get(aid, 0.0)) for aid in self.agent_ids)
            step_mask = sum(float(self.applicable_masks_storage[t].get(aid, 0.0)) for aid in self.agent_ids)
            num += disc * step_cost
            den += disc * step_mask
            if self.dones_storage[t]:
                disc = 1.0
            else:
                disc *= g
        return float(num / max(1.0, den))

    def compute_gae(
        self,
        next_value: np.ndarray,
        use_augmented_reward: bool = True,
        next_cost_value: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Compute Generalized Advantage Estimator (GAE) and discounted returns.

        Returns:
            advantages: Array of shape (T, num_agents)
            returns: Array of shape (T, num_agents)
            cost_advantages: Optional array of shape (T, num_agents)
            cost_returns: Optional array of shape (T, num_agents)
        """
        t_steps = len(self.dones_storage)
        advantages = np.zeros((t_steps, self.num_agents), dtype=np.float32)
        returns = np.zeros((t_steps, self.num_agents), dtype=np.float32)

        cost_advantages = np.zeros((t_steps, self.num_agents), dtype=np.float32)
        cost_returns = np.zeros((t_steps, self.num_agents), dtype=np.float32)

        last_gae = np.zeros(self.num_agents, dtype=np.float32)
        last_cost_gae = np.zeros(self.num_agents, dtype=np.float32)

        reward_storage = self.aug_rewards_storage if use_augmented_reward else self.raw_rewards_storage

        for t in reversed(range(t_steps)):
            is_done = self.dones_storage[t]
            mask = 0.0 if is_done else 1.0

            val_next = next_value if t == t_steps - 1 else self.values_storage[t + 1]
            val_cur = self.values_storage[t]

            step_rewards = np.array([reward_storage[t].get(aid, 0.0) for aid in self.agent_ids], dtype=np.float32)
            delta = step_rewards + self.gamma * val_next * mask - val_cur
            last_gae = delta + self.gamma * self.gae_lambda * mask * last_gae
            advantages[t] = last_gae
            returns[t] = advantages[t] + val_cur

            # Constraint cost GAE (for ConstrainedRL)
            cost_val_next = next_cost_value if t == t_steps - 1 else self.cost_values_storage[t + 1]
            if cost_val_next is None:
                cost_val_next = np.zeros(self.num_agents, dtype=np.float32)
            cost_val_cur = self.cost_values_storage[t]

            step_costs = np.array([self.cost_storage[t].get(aid, 0.0) for aid in self.agent_ids], dtype=np.float32)
            cost_delta = step_costs + self.gamma * cost_val_next * mask - cost_val_cur
            last_cost_gae = cost_delta + self.gamma * self.gae_lambda * mask * last_cost_gae
            cost_advantages[t] = last_cost_gae
            cost_returns[t] = cost_advantages[t] + cost_val_cur

        return advantages, returns, cost_advantages, cost_returns

    def get_batches(
        self,
        advantages: np.ndarray,
        returns: np.ndarray,
        batch_size: int = 64
    ) -> List[Dict[str, Any]]:
        """
        Generate random minibatches for PPO updates.
        """
        t_steps = len(self.dones_storage)
        indices = np.random.permutation(t_steps)
        batches = []

        for start in range(0, t_steps, batch_size):
            end = min(start + batch_size, t_steps)
            batch_indices = indices[start:end]

            batch_obs = [self.obs_storage[i] for i in batch_indices]
            batch_pos = [self.pos_storage[i] for i in batch_indices]
            batch_actions = [self.actions_storage[i] for i in batch_indices]
            batch_old_log_probs = [self.log_probs_storage[i] for i in batch_indices]
            batch_adv = advantages[batch_indices]
            batch_ret = returns[batch_indices]

            batches.append({
                "obs": batch_obs,
                "positions": batch_pos,
                "actions": batch_actions,
                "old_log_probs": batch_old_log_probs,
                "advantages": torch.tensor(batch_adv, dtype=torch.float32, device=self.device),
                "returns": torch.tensor(batch_ret, dtype=torch.float32, device=self.device),
                "indices": batch_indices,
                "gov_node_feats": [self.gov_node_feats_storage[i] for i in batch_indices],
                "gov_edge_index": [self.gov_edge_index_storage[i] for i in batch_indices],
                "gov_edge_weight": [self.gov_edge_weight_storage[i] for i in batch_indices],
                "applicable_masks": [self.applicable_masks_storage[i] for i in batch_indices],
            })

        return batches

