"""
Evaluation Metrics and Reward Accounting (Phase 2B).

Separates:
1. Raw Environment Return: True unaugmented task performance from environment.
2. Governance Penalty & Reputation: Independent compliance signals.
3. Policy Entropy: Exploration diagnostic, NOT explainability.
4. Jain's Fairness Index: Mathematically robust fairness across agents.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Union
import numpy as np


def jains_fairness_index(
    returns: Union[List[float], np.ndarray],
    mode: str = "cost_parity"
) -> float:
    """
    Compute Jain's Fairness Index over agent returns:
        J(x) = (sum(x_i))^2 / (N * sum(x_i^2))

    Mathematical Handling of Negative Returns:
    In MARL environments where returns are strictly negative (e.g. MPE distances/penalties R_i <= 0):
    1. 'cost_parity' (Recommended): Treats negative returns as positive costs C_i = -R_i > 0.
       The cost-parity index J(C) = (sum C_i)^2 / (N sum C_i^2) preserves scale-invariance,
       relative ratios, and monotonicity without artificial zero-clipping.
    2. 'affine_shift' (Legacy diagnostic): Shifts returns by min(returns): x'_i = R_i - min(R) + epsilon.
       Note: Subtracting min(R) maps the minimum payoff to near-zero, which artificially inflates
       relative variance and can invert fairness rankings between narrow and wide distributions.
    """
    arr = np.array(returns, dtype=np.float64).flatten()
    n = len(arr)
    if n <= 1:
        return 1.0

    # Check for identical returns
    if np.allclose(arr, arr[0]):
        return 1.0

    if mode == "cost_parity" and np.all(arr <= 0):
        cost = -arr
        sum_val = float(np.sum(cost))
        sum_sq = float(np.sum(cost ** 2))
        if sum_sq <= 1e-12:
            return 1.0
        jain = (sum_val ** 2) / (n * sum_sq)
        return float(np.clip(jain, 1.0 / n, 1.0))

    # Affine shift fallback
    min_val = np.min(arr)
    if min_val <= 0:
        shifted = arr - min_val + 1e-4
    else:
        shifted = arr

    sum_val = float(np.sum(shifted))
    sum_sq = float(np.sum(shifted ** 2))

    if sum_sq <= 1e-12:
        return 1.0

    jain = (sum_val ** 2) / (n * sum_sq)
    return float(np.clip(jain, 1.0 / n, 1.0))


@dataclass
class RewardAccounting:
    """
    Strict accounting separating environment return from governance signals.
    """
    raw_reward: float = 0.0
    constraint_penalty: float = 0.0
    reputation_bonus: float = 0.0
    entropy_bonus: float = 0.0
    augmented_reward: float = 0.0

    def compute_augmented(
        self,
        raw: float,
        constraint_violation: float,
        reputation: float,
        entropy: float,
        lambda_penalty: float = 1.0,
        delta_rep: float = 0.1,
        beta_entropy: float = 0.1
    ) -> float:
        """
        Compute non-redundant augmented step reward:
            R_aug = R_raw - lambda * c + delta * Rep + beta * H(pi)
        """
        self.raw_reward = float(raw)
        self.constraint_penalty = float(lambda_penalty * constraint_violation)
        self.reputation_bonus = float(delta_rep * reputation)
        self.entropy_bonus = float(beta_entropy * entropy)
        self.augmented_reward = float(
            self.raw_reward - self.constraint_penalty + self.reputation_bonus + self.entropy_bonus
        )
        return self.augmented_reward


def calculate_episode_metrics(
    agent_raw_returns: Dict[str, float],
    evaluator_summary: Dict[str, Any],
    policy_entropies: Optional[List[float]] = None
) -> Dict[str, Any]:
    """
    Assemble complete standardized episode evaluation metrics.
    """
    returns_list = list(agent_raw_returns.values())
    total_raw_return = float(np.sum(returns_list)) if returns_list else 0.0
    mean_raw_return = float(np.mean(returns_list)) if returns_list else 0.0
    fairness_cost = jains_fairness_index(returns_list, mode="cost_parity")
    fairness_shifted = jains_fairness_index(returns_list, mode="affine_shift")

    avg_entropy = (
        float(np.mean(policy_entropies)) if policy_entropies and len(policy_entropies) > 0 else 0.0
    )

    metrics = {
        "raw_return_total": total_raw_return,
        "raw_return_mean": mean_raw_return,
        "agent_raw_returns": agent_raw_returns.copy(),
        "jains_fairness": fairness_cost,
        "jains_fairness_shifted": fairness_shifted,
        "policy_entropy": avg_entropy,
        "episode_length": evaluator_summary.get("episode_total_steps", 0),
        "applicable_steps": evaluator_summary.get("episode_applicable_steps", 0),
        "violation_steps": evaluator_summary.get("episode_violation_steps", 0),
        "collision_events": evaluator_summary.get("episode_collision_events", 0),
        "violation_rate": evaluator_summary.get("episode_violation_rate"),
        "compliance_rate": evaluator_summary.get("episode_compliance_rate"),
        "compliance_formatted": evaluator_summary.get("episode_compliance_formatted", "N/A"),
    }
    return metrics

