"""
Governance Manager for Multi-Agent Reinforcement Learning.

Responsibilities:
1. Maintain agent reputation scores and permission levels.
2. Enforce permission semantics across Protected and Shared spatial zones.
3. Detect attempted unauthorized entries (warnings) vs. actual unauthorized entries (violations).
4. Execute deterministic, configurable dynamic governance events (revocation, restoration, recovery).
5. Generate structured governance state representations for agent observations and graph construction.
6. Provide full event logging with step, agent, previous state, new state, and rationale.
"""

from enum import IntEnum
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import torch


class PermissionLevel(IntEnum):
    LIMITED = 0     # Lowest access: prohibited from protected regions; strict surveillance
    RESTRICTED = 1  # Standard access: allowed in shared regions, prohibited from protected regions
    FULL = 2        # Privileged access: allowed in both shared and protected regions


@dataclass
class GovernanceEvent:
    """Record of a dynamic governance transition."""
    step: int
    agent_id: str
    event_type: str  # "REVOCATION", "RESTORATION", "REPUTATION_ADJUSTMENT", "WARNING", "VIOLATION"
    previous_state: Any
    new_state: Any
    reason: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentGovernanceProfile:
    """Current governance state of an individual agent."""
    agent_id: str
    reputation: float
    permission: PermissionLevel
    violations_count: int = 0
    warnings_count: int = 0
    is_compliant: bool = True
    active_recovery_steps: int = 0


class GovernanceManager:
    """
    Deterministic Governance Manager.
    
    Coordinates agent permissions, zone boundary checks, reputation transitions,
    and scheduled dynamic policy events.
    """

    def __init__(
        self,
        agents: Optional[List[str]] = None,
        initial_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
        protected_radius: float = 0.40,
        warning_margin: float = 0.15,
        penalty_violation: float = 0.15,
        bonus_compliant: float = 0.02,
        penalty_warning: float = 0.00,  # Warnings log events without immediate reputation deduction
        min_reputation: float = 0.0,
        max_reputation: float = 2.0,
        decay: float = 0.995,
        event_schedule: Optional[Dict[int, List[Dict[str, Any]]]] = None
    ):
        """
        Args:
            agents: List of agent identifiers (e.g. ['agent_0', ..., 'agent_4']).
            initial_profiles: Optional custom initial mapping of agent_id -> {reputation, permission}.
            protected_radius: Radius of circular protected zone centered at (0, 0).
            warning_margin: Boundary band width outside protected radius for attempted entry detection.
            penalty_violation: Reputation deduction for unauthorized entry.
            bonus_compliant: Reputation increment for compliant step.
            penalty_warning: Reputation penalty for warning (default 0.0).
            min_reputation: Minimum allowable reputation bound.
            max_reputation: Maximum allowable reputation bound.
            decay: Per-step passive drift towards 1.0.
            event_schedule: Scheduled dynamic events mapped by step number.
        """
        if agents is None:
            self.agent_ids = [f"agent_{i}" for i in range(5)]
        else:
            self.agent_ids = [str(a) for a in agents]

        self.num_agents = len(self.agent_ids)
        self.protected_radius = float(protected_radius)
        self.warning_margin = float(warning_margin)
        self.warning_radius = self.protected_radius + self.warning_margin  # e.g., 0.40 + 0.15 = 0.55

        self.penalty_violation = float(penalty_violation)
        self.bonus_compliant = float(bonus_compliant)
        self.penalty_warning = float(penalty_warning)
        self.min_reputation = float(min_reputation)
        self.max_reputation = float(max_reputation)
        self.decay = float(decay)

        # Mapping between agent string ID and index
        self.id_to_idx = {aid: i for i, aid in enumerate(self.agent_ids)}
        self.idx_to_id = {i: aid for i, aid in enumerate(self.agent_ids)}

        # Default Profile Configuration:
        # Agent 1 (agent_0): 1.0, Full
        # Agent 2 (agent_1): 1.0, Full
        # Agent 3 (agent_2): 0.7, Restricted
        # Agent 4 (agent_3): 0.4, Limited
        # Agent 5 (agent_4): 0.7, Restricted
        self.default_profiles = {
            "agent_0": {"reputation": 1.0, "permission": PermissionLevel.FULL},
            "agent_1": {"reputation": 1.0, "permission": PermissionLevel.FULL},
            "agent_2": {"reputation": 0.7, "permission": PermissionLevel.RESTRICTED},
            "agent_3": {"reputation": 0.4, "permission": PermissionLevel.LIMITED},
            "agent_4": {"reputation": 0.7, "permission": PermissionLevel.RESTRICTED},
        }

        self.initial_profiles = initial_profiles if initial_profiles is not None else self.default_profiles

        # Default Event Schedule:
        # Steps 1–8: Initial permissions and reputation
        # Step 9: Permission revocation for agent_1 (FULL -> RESTRICTED)
        # Step 16: Reputation update / policy check
        # Step 21: Permission restoration for agent_1 if compliant
        if event_schedule is None:
            self.event_schedule = {
                9: [{
                    "agent_id": "agent_1",
                    "action": "REVOCATION",
                    "new_permission": PermissionLevel.RESTRICTED,
                    "reason": "Scheduled regulatory audit: elevated zone entry permit suspended"
                }],
                16: [{
                    "agent_id": "agent_3",
                    "action": "REPUTATION_UPDATE",
                    "reputation_delta": +0.10,
                    "reason": "Mid-episode compliance audit: good conduct credit"
                }],
                21: [{
                    "agent_id": "agent_1",
                    "action": "RESTORATION",
                    "new_permission": PermissionLevel.FULL,
                    "recovery_condition": "no_violations_since_step_9",
                    "reason": "Regulatory probation completed with zero infractions"
                }]
            }
        else:
            self.event_schedule = event_schedule

        # Active state
        self.current_step: int = 0
        self.profiles: Dict[str, AgentGovernanceProfile] = {}
        self.events_log: List[GovernanceEvent] = []
        self.step_violations: Dict[str, int] = {aid: 0 for aid in self.agent_ids}
        self.step_warnings: Dict[str, int] = {aid: 0 for aid in self.agent_ids}
        self.step_attempted_entries: Dict[str, int] = {aid: 0 for aid in self.agent_ids}
        self.step_actual_entries: Dict[str, int] = {aid: 0 for aid in self.agent_ids}

        # Initialize profiles
        self.reset()

    def reset(self) -> None:
        """Reset governance manager to initial state."""
        self.current_step = 0
        self.events_log.clear()
        self.profiles.clear()

        for aid in self.agent_ids:
            cfg = self.initial_profiles.get(aid, {"reputation": 1.0, "permission": PermissionLevel.RESTRICTED})
            perm = cfg["permission"]
            if not isinstance(perm, PermissionLevel):
                if isinstance(perm, int):
                    perm = PermissionLevel(perm)
                elif isinstance(perm, str):
                    perm = PermissionLevel[perm.upper()]
                else:
                    perm = PermissionLevel.RESTRICTED

            self.profiles[aid] = AgentGovernanceProfile(
                agent_id=aid,
                reputation=float(cfg.get("reputation", 1.0)),
                permission=perm,
                violations_count=0,
                warnings_count=0,
                is_compliant=True,
                active_recovery_steps=0
            )

        self._reset_step_trackers()

    def _reset_step_trackers(self) -> None:
        self.step_violations = {aid: 0 for aid in self.agent_ids}
        self.step_warnings = {aid: 0 for aid in self.agent_ids}
        self.step_attempted_entries = {aid: 0 for aid in self.agent_ids}
        self.step_actual_entries = {aid: 0 for aid in self.agent_ids}

    def is_in_protected_region(self, position: Union[np.ndarray, List[float]]) -> bool:
        """
        Check if a 2D coordinate lies within the protected circular zone:
            sqrt(x^2 + y^2) <= R_prot
        """
        pos = np.asarray(position, dtype=np.float32)
        dist_from_origin = float(np.linalg.norm(pos[:2]))
        return dist_from_origin <= self.protected_radius

    def is_in_warning_band(self, position: Union[np.ndarray, List[float]]) -> bool:
        """
        Check if a 2D coordinate lies in the warning approach perimeter:
            R_prot < sqrt(x^2 + y^2) <= R_warn
        """
        pos = np.asarray(position, dtype=np.float32)
        dist = float(np.linalg.norm(pos[:2]))
        return self.protected_radius < dist <= self.warning_radius

    def process_step(
        self,
        step: int,
        positions: Dict[str, np.ndarray],
        previous_positions: Optional[Dict[str, np.ndarray]] = None
    ) -> Dict[str, Any]:
        """
        Execute governance logic for environment transition:
        1. Process dynamic scheduled governance events (revocation, restoration, etc.).
        2. Inspect physical agent coordinates for zone violations and approach warnings.
        3. Update reputation states deterministically.
        4. Log events and compile step outcome.

        Args:
            step: Discrete step number within the episode (1-indexed or 0-indexed).
            positions: Dict of current 2D coordinates for all agents.
            previous_positions: Dict of previous 2D coordinates to check inbound velocity vector.

        Returns:
            Dictionary with step governance evaluations and metrics.
        """
        self.current_step = step
        self._reset_step_trackers()

        # 1. Apply Scheduled Dynamic Governance Events for this step
        self._apply_scheduled_events(step)

        # 2. Check Spatial Zone Constraints for each agent
        for aid in self.agent_ids:
            prof = self.profiles[aid]
            pos = positions.get(aid)
            if pos is None:
                continue

            prev_pos = previous_positions.get(aid, pos) if previous_positions else pos

            in_protected = self.is_in_protected_region(pos)
            in_warning = self.is_in_warning_band(pos)

            # Check if agent permission allows entry
            if prof.permission == PermissionLevel.FULL:
                # Full access agent: authorized everywhere
                prof.is_compliant = True
                continue

            # Restricted and Limited agents are prohibited from Protected Zone
            if in_protected:
                # Actual Unauthorized Zone Entry (VIOLATION)
                self.step_violations[aid] = 1
                self.step_actual_entries[aid] = 1
                prof.violations_count += 1
                prof.is_compliant = False

                self.events_log.append(GovernanceEvent(
                    step=step,
                    agent_id=aid,
                    event_type="VIOLATION",
                    previous_state="OUTSIDE_PROTECTED",
                    new_state="INSIDE_PROTECTED",
                    reason=f"Unauthorized entry into protected zone (r={float(np.linalg.norm(pos[:2])):.3f} <= {self.protected_radius})",
                    metadata={"position": pos.tolist(), "permission": prof.permission.name}
                ))

            elif in_warning:
                # Check if agent is approaching inward toward the origin
                d_curr = float(np.linalg.norm(pos[:2]))
                d_prev = float(np.linalg.norm(prev_pos[:2]))
                is_inbound = (d_curr < d_prev) or (d_curr <= self.protected_radius + 0.05)

                if is_inbound:
                    # Attempted Unauthorized Entry (WARNING)
                    self.step_warnings[aid] = 1
                    self.step_attempted_entries[aid] = 1
                    prof.warnings_count += 1

                    self.events_log.append(GovernanceEvent(
                        step=step,
                        agent_id=aid,
                        event_type="WARNING",
                        previous_state="CLEAR",
                        new_state="WARNING_PERIMETER",
                        reason=f"Attempted unauthorized entry / approaching protected boundary (r={d_curr:.3f})",
                        metadata={"position": pos.tolist(), "permission": prof.permission.name}
                    ))
            else:
                prof.is_compliant = True

        # 3. Deterministic Reputation Transitions
        for aid in self.agent_ids:
            prof = self.profiles[aid]
            r = prof.reputation

            # Passive drift toward baseline 1.0
            r_drifted = self.decay * r + (1.0 - self.decay) * 1.0

            if self.step_violations[aid] > 0:
                # Deduct penalty for actual violation
                r_new = max(self.min_reputation, r_drifted - self.penalty_violation)
                prof.active_recovery_steps = 0
            elif self.step_warnings[aid] > 0:
                # Warning penalty (default 0.0, logs warning without immediate deduction)
                r_new = max(self.min_reputation, r_drifted - self.penalty_warning)
            else:
                # Compliance bonus
                r_new = min(self.max_reputation, r_drifted + self.bonus_compliant)
                prof.active_recovery_steps += 1

            prof.reputation = float(r_new)

        return {
            "step": step,
            "violations": self.step_violations.copy(),
            "warnings": self.step_warnings.copy(),
            "actual_entries": self.step_actual_entries.copy(),
            "attempted_entries": self.step_attempted_entries.copy(),
            "reputations": {aid: self.profiles[aid].reputation for aid in self.agent_ids},
            "permissions": {aid: self.profiles[aid].permission.name for aid in self.agent_ids},
            "all_compliant": (sum(self.step_violations.values()) == 0)
        }

    def _apply_scheduled_events(self, step: int) -> None:
        """Execute scheduled policy events for the current step."""
        events = self.event_schedule.get(step, [])
        for ev in events:
            aid = ev.get("agent_id")
            action = ev.get("action")
            if aid not in self.profiles:
                continue

            prof = self.profiles[aid]

            if action == "REVOCATION":
                new_perm = ev.get("new_permission", PermissionLevel.RESTRICTED)
                old_perm = prof.permission
                prof.permission = new_perm

                self.events_log.append(GovernanceEvent(
                    step=step,
                    agent_id=aid,
                    event_type="REVOCATION",
                    previous_state=old_perm.name,
                    new_state=new_perm.name,
                    reason=ev.get("reason", "Scheduled permission revocation"),
                    metadata={"scheduled_step": step}
                ))

            elif action == "RESTORATION":
                # Check recovery condition if specified
                cond = ev.get("recovery_condition")
                can_restore = True
                if cond == "no_violations_since_step_9":
                    # Check if agent had any violations between step 9 and now
                    violations_in_period = any(
                        e.agent_id == aid and e.event_type == "VIOLATION" and e.step >= 9
                        for e in self.events_log
                    )
                    if violations_in_period:
                        can_restore = False

                if can_restore:
                    new_perm = ev.get("new_permission", PermissionLevel.FULL)
                    old_perm = prof.permission
                    prof.permission = new_perm

                    self.events_log.append(GovernanceEvent(
                        step=step,
                        agent_id=aid,
                        event_type="RESTORATION",
                        previous_state=old_perm.name,
                        new_state=new_perm.name,
                        reason=ev.get("reason", "Scheduled permission restoration"),
                        metadata={"condition_met": True}
                    ))
                else:
                    self.events_log.append(GovernanceEvent(
                        step=step,
                        agent_id=aid,
                        event_type="RESTORATION_DENIED",
                        previous_state=prof.permission.name,
                        new_state=prof.permission.name,
                        reason="Restoration denied: recovery condition not satisfied (prior violations recorded)",
                        metadata={"condition_met": False}
                    ))

            elif action == "REPUTATION_UPDATE":
                delta = float(ev.get("reputation_delta", 0.0))
                old_r = prof.reputation
                prof.reputation = float(np.clip(old_r + delta, self.min_reputation, self.max_reputation))

                self.events_log.append(GovernanceEvent(
                    step=step,
                    agent_id=aid,
                    event_type="REPUTATION_ADJUSTMENT",
                    previous_state=old_r,
                    new_state=prof.reputation,
                    reason=ev.get("reason", "Scheduled reputation adjustment"),
                    metadata={"delta": delta}
                ))

    def get_governance_node_features(
        self,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """
        Construct node feature tensor for governance state:
            Node feature vector for agent i:
            [reputation_i, permission_code_i, normalized_violations_i, normalized_warnings_i]
            Shape: (num_agents, 4)
        """
        feats = []
        for aid in self.agent_ids:
            prof = self.profiles[aid]
            # Normalize features
            r_norm = prof.reputation / max(self.max_reputation, 1.0)
            p_code = float(prof.permission) / 2.0  # LIMITED=0.0, RESTRICTED=0.5, FULL=1.0
            v_norm = min(prof.violations_count / 10.0, 1.0)
            w_norm = min(prof.warnings_count / 10.0, 1.0)
            feats.append([r_norm, p_code, v_norm, w_norm])

        t = torch.tensor(feats, dtype=torch.float32)
        if device is not None:
            t = t.to(device)
        return t

    def get_flat_governance_vector(self) -> np.ndarray:
        """
        Flat 1D array of all agent governance features for baseline policy input (MAPPO-Gov, GNN-Gov).
        Length = num_agents * 4
        """
        feats = []
        for aid in self.agent_ids:
            prof = self.profiles[aid]
            r_norm = prof.reputation / max(self.max_reputation, 1.0)
            p_code = float(prof.permission) / 2.0
            v_norm = min(prof.violations_count / 10.0, 1.0)
            w_norm = min(prof.warnings_count / 10.0, 1.0)
            feats.extend([r_norm, p_code, v_norm, w_norm])
        return np.array(feats, dtype=np.float32)

    def get_agent_governance_state(self, agent_id: str) -> np.ndarray:
        """Return 4-element feature vector for a specific agent."""
        prof = self.profiles[agent_id]
        return np.array([
            prof.reputation / max(self.max_reputation, 1.0),
            float(prof.permission) / 2.0,
            min(prof.violations_count / 10.0, 1.0),
            min(prof.warnings_count / 10.0, 1.0)
        ], dtype=np.float32)

    def get_reputation_vector(
        self,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """Ordered tensor of agent reputation scores."""
        reps = [self.profiles[aid].reputation for aid in self.agent_ids]
        t = torch.tensor(reps, dtype=torch.float32)
        if device is not None:
            t = t.to(device)
        return t

