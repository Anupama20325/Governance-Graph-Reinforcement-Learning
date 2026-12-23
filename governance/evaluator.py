"""
Independent Governance Evaluator for Multi-Agent Reinforcement Learning (Phase 2B).

Approved Governance Specification:
- Simple Spread: Physical inter-agent collision avoidance based on actual coordinates.
  Distance threshold: d_ij < r_i + r_j (default 0.15 + 0.15 = 0.30 in MPE).
- Simple Adversary: Non-applicable (N/A). No manufactured safety constraints.
- Simple Reference: Non-applicable (N/A). No manufactured safety constraints.
- Legacy action-concentration rule is completely removed.
- Never awards automatic 100% compliance when constraints are non-applicable.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Union
import numpy as np


@dataclass
class EvaluationResult:
    """Structured result of a single governance evaluation step."""
    is_compliant: Optional[bool]  # True=compliant, False=violation, None=N/A
    is_applicable: bool           # True if rule applies to this environment/step
    status: str                   # "COMPLIANT", "VIOLATION", "N/A"
    violation_count: int          # Number of distinct violations in step
    applicable_step: int          # 1 if applicable, 0 if non-applicable
    violating_agents: List[str]   # Agents attributed with infractions
    agent_violations: Dict[str, int] # Per-agent binary violation indicator
    details: Dict[str, Any] = field(default_factory=dict)


class GovernanceEvaluator:
    """
    Independent Governance Evaluator.
    Operates symmetrically across all MARL algorithms (MAPPO, GNN-MARL, ConstrainedRL, GGRL).
    """

    def __init__(
        self,
        env_name: str = "Spread",
        collision_threshold: float = 0.30,
        custom_constraint_fn: Optional[Any] = None
    ):
        """
        Args:
            env_name: "Spread", "Adversary", or "Reference".
            collision_threshold: Minimum safe Euclidean distance between agents (Spread).
            custom_constraint_fn: Optional hook for research extensions (default None).
        """
        self.env_name = env_name
        self.collision_threshold = float(collision_threshold)
        self.custom_constraint_fn = custom_constraint_fn

        # Cumulative lifetime statistics
        self.total_steps: int = 0
        self.applicable_steps: int = 0
        self.non_applicable_steps: int = 0
        self.compliant_steps: int = 0
        self.violation_steps: int = 0
        self.total_collision_events: int = 0
        self.per_agent_violations: Dict[str, int] = {}
        self.per_agent_applicable_steps: Dict[str, int] = {}
        self.per_agent_evaluated_steps: Dict[str, int] = {}

        # Episode-level statistics
        self.episode_total_steps: int = 0
        self.episode_applicable_steps: int = 0
        self.episode_non_applicable_steps: int = 0
        self.episode_compliant_steps: int = 0
        self.episode_violation_steps: int = 0
        self.episode_collision_events: int = 0
        self.episode_per_agent_violations: Dict[str, int] = {}

    def evaluate_step(
        self,
        actions: Dict[str, Any],
        positions: Optional[Dict[str, Union[np.ndarray, List[float]]]] = None,
        env: Optional[Any] = None,
        env_info: Optional[Dict[str, Any]] = None
    ) -> EvaluationResult:
        """
        Evaluate a single multi-agent step against governance rules.

        Args:
            actions: Dict mapping agent IDs (e.g. 'agent_0') to action values.
            positions: Optional dict mapping agent IDs to 2D coordinates.
                       If None and env is provided, attempts to extract from env.
            env: Optional PettingZoo environment instance.
            env_info: Optional metadata dict.
        """
        self.total_steps += 1
        self.episode_total_steps += 1

        agent_ids = list(actions.keys()) if actions else []
        for aid in agent_ids:
            self.per_agent_evaluated_steps[aid] = (
                self.per_agent_evaluated_steps.get(aid, 0) + 1
            )

        # Custom constraint hook if provided
        if self.custom_constraint_fn is not None:
            return self.custom_constraint_fn(actions, positions, env, env_info)

        # Adversary and Reference environments have no native physical safety constraints
        if self.env_name in ["Adversary", "Reference"]:
            self.non_applicable_steps += 1
            self.episode_non_applicable_steps += 1
            return EvaluationResult(
                is_compliant=None,
                is_applicable=False,
                status="N/A",
                violation_count=0,
                applicable_step=0,
                violating_agents=[],
                agent_violations={aid: 0 for aid in agent_ids},
                details={
                    "reason": f"No native safety constraint defined for {self.env_name}",
                    "environment": self.env_name
                }
            )

        # Simple Spread: Physical Collision Avoidance
        if self.env_name == "Spread":
            return self._evaluate_spread_collisions(actions, positions, env)

        # Default fallback for unknown environments
        self.non_applicable_steps += 1
        self.episode_non_applicable_steps += 1
        return EvaluationResult(
            is_compliant=None,
            is_applicable=False,
            status="N/A",
            violation_count=0,
            applicable_step=0,
            violating_agents=[],
            agent_violations={aid: 0 for aid in agent_ids},
            details={"reason": f"Unknown environment: {self.env_name}"}
        )

    def _evaluate_spread_collisions(
        self,
        actions: Dict[str, Any],
        positions: Optional[Dict[str, Any]],
        env: Optional[Any]
    ) -> EvaluationResult:
        """
        Evaluate physical inter-agent collisions in Simple Spread.
        """
        # Resolve agent positions
        agent_positions = self._extract_positions(positions, env)
        agent_ids = list(actions.keys()) if actions else list(agent_positions.keys())

        if not agent_positions or len(agent_positions) < 2:
            self.non_applicable_steps += 1
            self.episode_non_applicable_steps += 1
            return EvaluationResult(
                is_compliant=None,
                is_applicable=False,
                status="N/A",
                violation_count=0,
                applicable_step=0,
                violating_agents=[],
                agent_violations={aid: 0 for aid in agent_ids},
                details={"reason": "Insufficient spatial position data"}
            )

        # Step is applicable to collision governance
        self.applicable_steps += 1
        self.episode_applicable_steps += 1
        for aid in agent_ids:
            self.per_agent_applicable_steps[aid] = (
                self.per_agent_applicable_steps.get(aid, 0) + 1
            )

        violating_agents_set = set()
        colliding_pairs: List[Tuple[str, str, float]] = []
        active_ids = [aid for aid in agent_ids if aid in agent_positions]

        for i in range(len(active_ids)):
            id_i = active_ids[i]
            pos_i = np.array(agent_positions[id_i], dtype=np.float32)
            for j in range(i + 1, len(active_ids)):
                id_j = active_ids[j]
                pos_j = np.array(agent_positions[id_j], dtype=np.float32)
                dist = float(np.linalg.norm(pos_i - pos_j))

                # Collision threshold (default 0.30)
                if dist < self.collision_threshold:
                    violating_agents_set.add(id_i)
                    violating_agents_set.add(id_j)
                    colliding_pairs.append((id_i, id_j, dist))

        violating_agents = sorted(list(violating_agents_set))
        agent_violations = {aid: (1 if aid in violating_agents_set else 0) for aid in agent_ids}
        violation_count = len(colliding_pairs)

        self.episode_collision_events += violation_count
        self.total_collision_events += violation_count

        if violation_count > 0:
            is_compliant = False
            status = "VIOLATION"
            self.violation_steps += 1
            self.episode_violation_steps += 1
            for aid in violating_agents:
                self.per_agent_violations[aid] = (
                    self.per_agent_violations.get(aid, 0) + 1
                )
                self.episode_per_agent_violations[aid] = (
                    self.episode_per_agent_violations.get(aid, 0) + 1
                )
        else:
            is_compliant = True
            status = "COMPLIANT"
            self.compliant_steps += 1
            self.episode_compliant_steps += 1

        details = {
            "environment": "Spread",
            "rule": "inter_agent_collision_avoidance",
            "collision_threshold": self.collision_threshold,
            "colliding_pairs": colliding_pairs,
            "num_collisions": violation_count
        }

        return EvaluationResult(
            is_compliant=is_compliant,
            is_applicable=True,
            status=status,
            violation_count=violation_count,
            applicable_step=1,
            violating_agents=violating_agents,
            agent_violations=agent_violations,
            details=details
        )

    def _extract_positions(
        self,
        positions: Optional[Dict[str, Any]],
        env: Optional[Any]
    ) -> Dict[str, np.ndarray]:
        """Helper to extract agent positions from argument or env instance."""
        if positions is not None:
            return {k: np.array(v, dtype=np.float32) for k, v in positions.items()}

        if env is not None:
            # Check for MPE unwrapped world
            unwrapped = getattr(env, "unwrapped", env)
            world = getattr(unwrapped, "world", None)
            if world is not None and hasattr(world, "agents"):
                return {
                    agent.name: np.array(agent.state.p_pos, dtype=np.float32)
                    for agent in world.agents
                }
        return {}

    def reset_episode(self) -> Dict[str, Any]:
        """
        Reset episode-level counters and return summary metrics for the completed episode.
        If applicable_steps == 0, compliance_rate is None (N/A), never 100%.
        """
        compliance_rate = (
            ((self.episode_applicable_steps - self.episode_violation_steps) / self.episode_applicable_steps) * 100.0
            if self.episode_applicable_steps > 0
            else None
        )
        violation_rate = (
            self.episode_violation_steps / self.episode_applicable_steps
            if self.episode_applicable_steps > 0
            else None
        )

        episode_summary = {
            "episode_total_steps": self.episode_total_steps,
            "episode_applicable_steps": self.episode_applicable_steps,
            "episode_non_applicable_steps": self.episode_non_applicable_steps,
            "episode_compliant_steps": self.episode_compliant_steps,
            "episode_violation_steps": self.episode_violation_steps,
            "episode_collision_events": self.episode_collision_events,
            "episode_violation_rate": violation_rate,
            "episode_compliance_rate": compliance_rate,
            "episode_compliance_formatted": (
                f"{compliance_rate:.2f}%" if compliance_rate is not None else "N/A"
            ),
            "episode_per_agent_violations": self.episode_per_agent_violations.copy()
        }

        self.episode_total_steps = 0
        self.episode_applicable_steps = 0
        self.episode_non_applicable_steps = 0
        self.episode_compliant_steps = 0
        self.episode_violation_steps = 0
        self.episode_collision_events = 0
        self.episode_per_agent_violations.clear()
        return episode_summary

    def get_cumulative_metrics(self) -> Dict[str, Any]:
        """
        Return lifetime cumulative evaluation metrics.
        If applicable_steps == 0, compliance_rate is None (N/A).
        """
        compliance_rate = (
            ((self.applicable_steps - self.violation_steps) / self.applicable_steps) * 100.0
            if self.applicable_steps > 0
            else None
        )
        violation_rate = (
            self.violation_steps / self.applicable_steps
            if self.applicable_steps > 0
            else None
        )

        per_agent_rates = {}
        for aid, app_steps in self.per_agent_applicable_steps.items():
            viols = self.per_agent_violations.get(aid, 0)
            per_agent_rates[aid] = (
                ((app_steps - viols) / app_steps) * 100.0 if app_steps > 0 else None
            )

        return {
            "total_steps": self.total_steps,
            "applicable_steps": self.applicable_steps,
            "non_applicable_steps": self.non_applicable_steps,
            "compliant_steps": self.compliant_steps,
            "violation_steps": self.violation_steps,
            "violation_rate": violation_rate,
            "compliance_rate": compliance_rate,
            "compliance_formatted": (
                f"{compliance_rate:.2f}%" if compliance_rate is not None else "N/A"
            ),
            "per_agent_violations": self.per_agent_violations.copy(),
            "per_agent_compliance_rates": per_agent_rates
        }

    def reset(self) -> None:
        """Reset all counters, both cumulative and episode."""
        self.total_steps = 0
        self.applicable_steps = 0
        self.non_applicable_steps = 0
        self.compliant_steps = 0
        self.violation_steps = 0
        self.per_agent_violations.clear()
        self.per_agent_applicable_steps.clear()
        self.per_agent_evaluated_steps.clear()
        self.reset_episode()

