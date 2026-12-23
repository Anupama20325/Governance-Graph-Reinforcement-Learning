"""
Governance-Sensitive Simple Spread Environment.

Extends PettingZoo MPE Simple Spread with a structured governance layer:
1. Retains 5 agents, 5 landmarks, 2D continuous kinematics, Discrete(5) actions,
   and standard environmental reward calculation.
2. Partitions the workspace into a Protected Region (circular, r <= R_prot = 0.40)
   and a Shared Region (r > R_prot).
3. Configures heterogeneous initial agent permissions:
   - Agent 1 (agent_0): 1.0, FULL
   - Agent 2 (agent_1): 1.0, FULL
   - Agent 3 (agent_2): 0.7, RESTRICTED
   - Agent 4 (agent_3): 0.4, LIMITED
   - Agent 5 (agent_4): 0.7, RESTRICTED
4. Guarantees task feasibility: 2 landmarks allocated in protected zone, 3 in shared zone.
5. Deterministically tracks attempted entries (warnings) and actual entries (violations).
6. Executes dynamic governance event schedules.
"""

from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
from mpe2 import simple_spread_v3
from governance.governance_manager import GovernanceManager, PermissionLevel


class GovernanceSpreadEnv:
    """
    Parallel environment wrapper for Governance-Sensitive Simple Spread.
    """

    def __init__(
        self,
        num_agents: int = 5,
        num_landmarks: int = 5,
        max_cycles: int = 25,
        protected_radius: float = 0.40,
        warning_margin: float = 0.15,
        initial_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
        event_schedule: Optional[Dict[int, List[Dict[str, Any]]]] = None,
        continuous_actions: bool = False,
        seed: Optional[int] = None
    ):
        self.num_agents = num_agents
        self.num_landmarks = num_landmarks
        self.max_cycles = max_cycles
        self.protected_radius = float(protected_radius)
        self.warning_margin = float(warning_margin)
        self.continuous_actions = continuous_actions

        # Underlying MPE parallel environment
        self.env = simple_spread_v3.parallel_env(
            N=self.num_agents,
            local_ratio=0.5,
            max_cycles=self.max_cycles,
            continuous_actions=self.continuous_actions
        )

        self.possible_agents = self.env.possible_agents[:]
        self.agents = self.possible_agents[:]

        # Initialize Governance Manager
        self.governance_manager = GovernanceManager(
            agents=self.possible_agents,
            initial_profiles=initial_profiles,
            protected_radius=self.protected_radius,
            warning_margin=self.warning_margin,
            event_schedule=event_schedule
        )

        self.current_step = 0
        self.prev_positions: Dict[str, np.ndarray] = {}
        self.latest_gov_info: Dict[str, Any] = {}

    def observation_space(self, agent_id: str):
        return self.env.observation_space(agent_id)

    def action_space(self, agent_id: str):
        return self.env.action_space(agent_id)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        """
        Reset environment and initialize feasible landmark positions.
        """
        obs, infos = self.env.reset(seed=seed, options=options)
        self.agents = self.possible_agents[:]
        self.current_step = 0
        self.governance_manager.reset()

        # Enforce task feasibility:
        # Guarantee that landmarks are distributed between protected (2) and shared (3) zones
        self._enforce_landmark_feasibility(seed=seed)

        # Recompute step-0 observations so landmark-relative coordinates reflect the
        # overwritten feasible landmark positions immediately (not PettingZoo's pre-move coords).
        obs = self._recompute_observations(obs)

        # Record initial positions
        self.prev_positions = self.extract_agent_positions()
        # Initial step 0 evaluation
        self.latest_gov_info = self.governance_manager.process_step(
            step=0,
            positions=self.prev_positions,
            previous_positions=self.prev_positions
        )

        for aid in self.agents:
            if aid not in infos:
                infos[aid] = {}
            infos[aid]["governance"] = self.latest_gov_info

        return obs, infos

    def _recompute_observations(self, fallback_obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Recompute agent observations from the underlying MPE scenario after landmark placement."""
        unwrapped = getattr(self.env, "unwrapped", self.env)
        world = getattr(unwrapped, "world", None)
        scenario = getattr(unwrapped, "scenario", None)
        if world is None or scenario is None or not hasattr(scenario, "observation"):
            return fallback_obs
        recomputed = {}
        for agent in world.agents:
            recomputed[agent.name] = np.asarray(scenario.observation(agent, world), dtype=np.float32)
        return recomputed

    def _enforce_landmark_feasibility(self, seed: Optional[int] = None):
        """
        Position landmarks symmetrically so that:
        - Exactly 2 landmarks are inside the Protected Zone (r <= 0.30).
        - Exactly 3 landmarks are in the Shared Zone (r >= 0.55).
        This guarantees that the 2 Full-permission agents can cover protected landmarks,
        and the 3 Restricted/Limited agents can cover shared landmarks without violation.
        """
        unwrapped = getattr(self.env, "unwrapped", self.env)
        world = getattr(unwrapped, "world", None)
        if world is None or not hasattr(world, "landmarks"):
            return

        rng = np.random.RandomState(seed) if seed is not None else np.random

        # 2 Protected landmark targets (angles at 0 and pi, radius ~0.25)
        r_prot = 0.25
        prot_positions = [
            np.array([r_prot * np.cos(0.0), r_prot * np.sin(0.0)], dtype=np.float32),
            np.array([r_prot * np.cos(np.pi), r_prot * np.sin(np.pi)], dtype=np.float32)
        ]

        # 3 Shared landmark targets (angles at pi/2, 7pi/6, 11pi/6, radius ~0.65)
        r_shared = 0.65
        shared_angles = [np.pi / 2.0, 7.0 * np.pi / 6.0, 11.0 * np.pi / 6.0]
        shared_positions = [
            np.array([r_shared * np.cos(th), r_shared * np.sin(th)], dtype=np.float32)
            for th in shared_angles
        ]

        all_target_positions = prot_positions + shared_positions

        for i, lm in enumerate(world.landmarks):
            if i < len(all_target_positions):
                lm.state.p_pos = np.copy(all_target_positions[i])
                lm.state.p_vel = np.zeros(2, dtype=np.float32)

    def step(self, actions: Dict[str, Any]):
        """
        Execute environment step with governance evaluation.
        """
        self.current_step += 1

        next_obs, rewards, terminations, truncations, infos = self.env.step(actions)
        current_positions = self.extract_agent_positions()

        # Execute governance processing for this step
        gov_info = self.governance_manager.process_step(
            step=self.current_step,
            positions=current_positions,
            previous_positions=self.prev_positions
        )
        self.latest_gov_info = gov_info
        self.prev_positions = current_positions

        for aid in self.possible_agents:
            if aid not in infos:
                infos[aid] = {}
            infos[aid]["governance"] = gov_info

        return next_obs, rewards, terminations, truncations, infos

    def extract_agent_positions(self) -> Dict[str, np.ndarray]:
        """Extract current (x, y) coordinates of all agents."""
        unwrapped = getattr(self.env, "unwrapped", self.env)
        world = getattr(unwrapped, "world", None)
        if world is None or not hasattr(world, "agents"):
            return {aid: np.zeros(2, dtype=np.float32) for aid in self.possible_agents}

        return {
            agent.name: np.array(agent.state.p_pos[:2], dtype=np.float32)
            for agent in world.agents
        }

    def extract_landmark_positions(self) -> Dict[str, np.ndarray]:
        """Extract (x, y) coordinates of all landmarks."""
        unwrapped = getattr(self.env, "unwrapped", self.env)
        world = getattr(unwrapped, "world", None)
        if world is None or not hasattr(world, "landmarks"):
            return {}

        return {
            f"landmark_{i}": np.array(lm.state.p_pos[:2], dtype=np.float32)
            for i, lm in enumerate(world.landmarks)
        }

    def get_governance_node_features(self, device=None):
        return self.governance_manager.get_governance_node_features(device=device)

    def get_flat_governance_vector(self) -> np.ndarray:
        return self.governance_manager.get_flat_governance_vector()

    def get_agent_governance_state(self, agent_id: str) -> np.ndarray:
        return self.governance_manager.get_agent_governance_state(agent_id)

    def close(self):
        self.env.close()

