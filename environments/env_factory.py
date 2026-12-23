"""
Environment Factory for PettingZoo MPE Benchmarks (Phase 2B).

Environments:
1. Spread (simple_spread_v3): N cooperative agents, N landmarks. Action space: Discrete(5).
2. Adversary (simple_adversary_v3): 1 adversary, N good agents. Heterogeneous obs, Action space: Discrete(5).
3. Reference (simple_reference_v3): 2 agents, 3 landmarks. Native Action space: Discrete(50) [say_10 x move_5].
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from mpe2 import (
    simple_spread_v3,
    simple_adversary_v3,
    simple_reference_v3
)


def make_env(
    env_name: str = "Spread",
    num_agents: int = 5,
    max_cycles: int = 25,
    continuous_actions: bool = False,
    seed: Optional[int] = None
):
    """
    Instantiate a fresh PettingZoo parallel environment.

    Args:
        env_name: "Spread", "Adversary", or "Reference".
        num_agents: Number of agents (for Spread and Adversary).
        max_cycles: Episode horizon.
        continuous_actions: False for discrete actions.
        seed: Optional integer seed.
    """
    if env_name == "Spread":
        env = simple_spread_v3.parallel_env(
            N=num_agents,
            local_ratio=0.5,
            max_cycles=max_cycles,
            continuous_actions=continuous_actions
        )
    elif env_name == "Adversary":
        env = simple_adversary_v3.parallel_env(
            N=num_agents,
            max_cycles=max_cycles,
            continuous_actions=continuous_actions
        )
    elif env_name == "Reference":
        # Native Reference has fixed 2 agents and Discrete(50) action space
        env = simple_reference_v3.parallel_env(
            local_ratio=0.5,
            max_cycles=max_cycles,
            continuous_actions=continuous_actions
        )
    elif env_name == "GovernanceSpread":
        from environments.governance_spread import GovernanceSpreadEnv
        env = GovernanceSpreadEnv(
            num_agents=num_agents,
            max_cycles=max_cycles,
            continuous_actions=continuous_actions,
            seed=seed
        )
    else:
        raise ValueError(f"Unknown environment name: {env_name}. Must be Spread, Adversary, Reference, or GovernanceSpread.")

    return env


def get_env_spaces(env) -> Dict[str, Dict[str, Any]]:
    """
    Inspect agent observation and action spaces.
    Handles heterogeneous agent configurations (e.g. Adversary).
    """
    spaces = {}
    for aid in env.possible_agents:
        obs_space = env.observation_space(aid)
        act_space = env.action_space(aid)

        obs_dim = obs_space.shape[0] if hasattr(obs_space, "shape") else int(obs_space.n)
        act_dim = act_space.n if hasattr(act_space, "n") else act_space.shape[0]

        spaces[aid] = {
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "obs_space": obs_space,
            "act_space": act_space
        }
    return spaces


def extract_agent_positions(env) -> Dict[str, np.ndarray]:
    """
    Extract 2D physical coordinates of all agents from the underlying MPE world.
    """
    unwrapped = getattr(env, "unwrapped", env)
    world = getattr(unwrapped, "world", None)
    if world is None or not hasattr(world, "agents"):
        return {}

    return {
        agent.name: np.array(agent.state.p_pos, dtype=np.float32)
        for agent in world.agents
    }


def extract_agent_sizes(env) -> Dict[str, float]:
    """Extract physical radii of all agents."""
    unwrapped = getattr(env, "unwrapped", env)
    world = getattr(unwrapped, "world", None)
    if world is None or not hasattr(world, "agents"):
        return {}

    return {
        agent.name: float(agent.size)
        for agent in world.agents
    }

