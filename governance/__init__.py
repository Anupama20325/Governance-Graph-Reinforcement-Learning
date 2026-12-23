"""
Governance module for GGRL (Phase 2B).
Contains independent governance evaluation, reputation management, and metrics.
"""

from governance.evaluator import GovernanceEvaluator, EvaluationResult
from governance.reputation import ReputationLedger
from governance.metrics import (
    jains_fairness_index,
    calculate_episode_metrics,
    RewardAccounting
)

__all__ = [
    "GovernanceEvaluator",
    "EvaluationResult",
    "ReputationLedger",
    "jains_fairness_index",
    "calculate_episode_metrics",
    "RewardAccounting",
]

