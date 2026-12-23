"""
Environments module for GGRL (Phase 2B).
"""

from environments.env_factory import (
    make_env,
    get_env_spaces,
    extract_agent_positions,
    extract_agent_sizes
)
from environments.governance_spread import GovernanceSpreadEnv

__all__ = [
    "make_env",
    "get_env_spaces",
    "extract_agent_positions",
    "extract_agent_sizes",
    "GovernanceSpreadEnv"
]

