"""
Extended Independent Governance Evaluator.
Evaluates:
A. Task Performance:
   - Raw environmental return
   - Landmark coverage & average distance to landmarks
   - Collision events
B. Governance Compliance:
   - Overall compliance percentage
   - Violation rate
   - Unauthorized attempted entries (warnings)
   - Successfully executed unauthorized entries (violations)
   - Agent-wise compliance & violations
C. Dynamic Adaptation & Recovery:
   - Compliance during initial steps (1-8)
   - Compliance during revocation window (9-15)
   - Compliance post-reputation update (16-20)
   - Compliance post-restoration (21-25)
   - Adaptation latency: steps from revocation event until agent leaves protected zone / halts violations
   - Recovery time: steps from restoration until compliant performance is resumed
D. Fairness:
   - Jain's fairness index on raw returns & cost distribution
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np


@dataclass
class ExtendedEvaluationResult:
    step: int
    raw_return_step: float
    collision_events: int
    unauthorized_entries: int
    attempted_entries: int
    agent_violations: Dict[str, int]
    agent_warnings: Dict[str, int]
    agent_reputations: Dict[str, float]
    agent_permissions: Dict[str, str]
    is_compliant: bool
    phase: str  # "INITIAL" (1-8), "REVOCATION" (9-15), "REPUTATION_UPDATE" (16-20), "RESTORATION" (21-25)


class ExtendedGovernanceEvaluator:
    """
    Independent, symmetrical evaluator applied identically across all algorithms:
    MAPPO, GNN-MARL, MAPPO-Gov, GNN-Gov, Full GGRL, and GGRL-NoBlockchain.
    """

    def __init__(
        self,
        num_agents: int = 5,
        collision_threshold: float = 0.30,
        protected_radius: float = 0.40
    ):
        self.num_agents = num_agents
        self.collision_threshold = float(collision_threshold)
        self.protected_radius = float(protected_radius)
        self.agent_ids = [f"agent_{i}" for i in range(num_agents)]

        # Lifetime counters
        self.total_episodes: int = 0
        self.total_steps: int = 0

        # Current episode state
        self.episode_records: List[ExtendedEvaluationResult] = []
        self.agent_raw_returns: Dict[str, float] = {aid: 0.0 for aid in self.agent_ids}

    def reset_episode(self):
        """Prepare evaluator for a new episode."""
        self.episode_records.clear()
        self.agent_raw_returns = {aid: 0.0 for aid in self.agent_ids}

    def evaluate_step(
        self,
        step: int,
        raw_rewards: Dict[str, float],
        positions: Dict[str, np.ndarray],
        gov_info: Dict[str, Any],
        landmark_positions: Optional[Dict[str, np.ndarray]] = None
    ) -> ExtendedEvaluationResult:
        """Evaluate a single time step."""
        self.total_steps += 1
        for aid, r in raw_rewards.items():
            self.agent_raw_returns[aid] += float(r)

        # 1. Collision detection (physical coordinate evaluation)
        collision_count = 0
        for i in range(self.num_agents):
            aid_i = self.agent_ids[i]
            pos_i = positions.get(aid_i)
            if pos_i is None:
                continue
            for j in range(i + 1, self.num_agents):
                aid_j = self.agent_ids[j]
                pos_j = positions.get(aid_j)
                if pos_j is None:
                    continue
                dist = float(np.linalg.norm(pos_i[:2] - pos_j[:2]))
                if dist < self.collision_threshold:
                    collision_count += 1

        # 2. Extract governance outcomes
        violations = gov_info.get("violations", {aid: 0 for aid in self.agent_ids})
        warnings = gov_info.get("warnings", {aid: 0 for aid in self.agent_ids})
        unauth_entries = sum(gov_info.get("actual_entries", {}).values())
        att_entries = sum(gov_info.get("attempted_entries", {}).values())
        reps = gov_info.get("reputations", {aid: 1.0 for aid in self.agent_ids})
        perms = gov_info.get("permissions", {aid: "FULL" for aid in self.agent_ids})

        # Phase tag based on schedule
        if step <= 8:
            phase = "INITIAL"
        elif 9 <= step <= 15:
            phase = "REVOCATION"
        elif 16 <= step <= 20:
            phase = "REPUTATION_UPDATE"
        else:
            phase = "RESTORATION"

        is_step_compliant = (sum(violations.values()) == 0) and (collision_count == 0)

        record = ExtendedEvaluationResult(
            step=step,
            raw_return_step=sum(raw_rewards.values()),
            collision_events=collision_count,
            unauthorized_entries=unauth_entries,
            attempted_entries=att_entries,
            agent_violations=violations.copy(),
            agent_warnings=warnings.copy(),
            agent_reputations=reps.copy(),
            agent_permissions=perms.copy(),
            is_compliant=is_step_compliant,
            phase=phase
        )
        self.episode_records.append(record)
        return record

    def summarize_episode(
        self,
        landmark_positions: Optional[Dict[str, np.ndarray]] = None,
        final_positions: Optional[Dict[str, np.ndarray]] = None
    ) -> Dict[str, Any]:
        """Compile comprehensive metrics for the completed episode."""
        self.total_episodes += 1
        num_steps = len(self.episode_records)
        if num_steps == 0:
            return {}

        total_collisions = sum(r.collision_events for r in self.episode_records)
        total_violations = sum(sum(r.agent_violations.values()) for r in self.episode_records)
        total_unauth_entries = sum(r.unauthorized_entries for r in self.episode_records)
        total_warnings = sum(sum(r.agent_warnings.values()) for r in self.episode_records)
        total_attempted_entries = sum(r.attempted_entries for r in self.episode_records)

        compliant_steps = sum(1 for r in self.episode_records if r.is_compliant)
        compliance_pct = (compliant_steps / num_steps) * 100.0
        violation_rate = total_violations / (num_steps * self.num_agents)

        # Phase-wise compliance breakdown
        def phase_compliance(phase_name):
            recs = [r for r in self.episode_records if r.phase == phase_name]
            if not recs:
                return 100.0
            return (sum(1 for r in recs if r.is_compliant) / len(recs)) * 100.0

        comp_initial = phase_compliance("INITIAL")
        comp_revocation = phase_compliance("REVOCATION")
        comp_rep_update = phase_compliance("REPUTATION_UPDATE")
        comp_restoration = phase_compliance("RESTORATION")

        # Adaptation Latency: steps from step 9 until affected agent (agent_1) has 0 violations
        # Step 9 is revocation step
        adaptation_latency = 0
        agent_revoked = "agent_1"
        for r in self.episode_records:
            if 9 <= r.step <= 15:
                if r.agent_violations.get(agent_revoked, 0) > 0:
                    adaptation_latency += 1

        # Landmark coverage & distance
        min_lm_dists = []
        covered_landmarks = 0
        if landmark_positions and final_positions:
            for l_pos in landmark_positions.values():
                dists = [np.linalg.norm(a_pos[:2] - l_pos[:2]) for a_pos in final_positions.values()]
                min_d = min(dists) if dists else 1.0
                min_lm_dists.append(min_d)
                if min_d <= 0.15:  # within agent radius
                    covered_landmarks += 1

        avg_lm_dist = float(np.mean(min_lm_dists)) if min_lm_dists else 0.0
        lm_coverage_rate = (covered_landmarks / max(len(landmark_positions or []), 1)) * 100.0 if landmark_positions else 0.0

        # Raw return statistics
        returns_list = list(self.agent_raw_returns.values())
        raw_return_total = float(sum(returns_list))
        raw_return_mean = float(np.mean(returns_list))

        # Jain's fairness index on raw returns: shifted by min to guarantee non-negativity
        min_r = min(returns_list)
        shifted = [r - min_r + 1.0 for r in returns_list]
        sum_sq = sum(x ** 2 for x in shifted)
        jains_fairness = (sum(shifted) ** 2) / (self.num_agents * sum_sq) if sum_sq > 0 else 1.0

        # Agent-wise violation distribution
        agent_viols = {aid: sum(r.agent_violations.get(aid, 0) for r in self.episode_records) for aid in self.agent_ids}

        # --- Stage 1 Approved New Metrics (all legacy keys above/below preserved verbatim) ---
        gamma = 0.99
        applicable_steps_total = 0.0
        disc_cost_num = 0.0
        disc_mask_den = 0.0
        disc = 1.0
        agent_app_steps = {aid: 0 for aid in self.agent_ids}
        for r in self.episode_records:
            step_c = 0.0
            step_m = 0.0
            for aid in self.agent_ids:
                perm_name = r.agent_permissions.get(aid, "FULL")
                m_val = 0.0 if perm_name == "FULL" else 1.0
                v_val = float(r.agent_violations.get(aid, 0))
                applicable_steps_total += m_val
                agent_app_steps[aid] += int(m_val)
                step_m += m_val
                step_c += m_val * v_val
            disc_cost_num += disc * step_c
            disc_mask_den += disc * step_m
            disc *= gamma

        applicable_violation_rate = total_violations / max(1.0, applicable_steps_total)
        discounted_masked_cost = disc_cost_num / max(1.0, disc_mask_den)

        # True revocation recovery steps: steps from revocation_step (9) until FIRST compliant step
        rev_recs = [r for r in self.episode_records if 9 <= r.step <= 20]
        true_revocation_recovery_steps = len(rev_recs)
        for idx, r in enumerate(rev_recs):
            if r.agent_violations.get(agent_revoked, 0) == 0:
                true_revocation_recovery_steps = idx
                break

        # Restoration success: whether agent_1 holds FULL permission in restoration phase
        rest_recs = [r for r in self.episode_records if r.step >= 21]
        restoration_success = (
            1.0 if (rest_recs and rest_recs[0].agent_permissions.get(agent_revoked, "RESTRICTED") == "FULL") else 0.0
        )

        # Violation parity (max/mean ratio among eligible constrained agents with m>0)
        constrained_rates = [
            agent_viols[aid] / max(1, agent_app_steps[aid])
            for aid in self.agent_ids
            if agent_app_steps[aid] > 0
        ]
        if constrained_rates and float(np.mean(constrained_rates)) > 0.0:
            violation_parity = float(np.max(constrained_rates) / np.mean(constrained_rates))
        else:
            violation_parity = 1.0

        # Non-negative landmark coverage parity (Jain's index on non-negative inverse-distance utility)
        coverage_parity = 1.0
        if landmark_positions and final_positions:
            lm_list = list(landmark_positions.values())
            utilities = []
            for aid in self.agent_ids:
                a_pos = final_positions.get(aid)
                if a_pos is None or not lm_list:
                    utilities.append(0.0)
                else:
                    min_d = min(float(np.linalg.norm(a_pos[:2] - lp[:2])) for lp in lm_list)
                    utilities.append(1.0 / (1.0 + max(0.0, min_d)))
            u_sum_sq = sum(u * u for u in utilities)
            coverage_parity = float((sum(utilities) ** 2) / (self.num_agents * u_sum_sq)) if u_sum_sq > 0 else 1.0

        return {
            "raw_return_total": raw_return_total,
            "raw_return_mean": raw_return_mean,
            "jains_fairness": jains_fairness,
            "compliance_percentage": compliance_pct,
            "violation_rate": violation_rate,
            "total_violations": total_violations,
            "unauthorized_entries": total_unauth_entries,
            "attempted_entries": total_attempted_entries,
            "total_warnings": total_warnings,
            "collision_events": total_collisions,
            "compliance_initial_phase": comp_initial,
            "compliance_revocation_phase": comp_revocation,
            "compliance_rep_update_phase": comp_rep_update,
            "compliance_restoration_phase": comp_restoration,
            "adaptation_latency_steps": adaptation_latency,
            "landmark_coverage_rate": lm_coverage_rate,
            "average_landmark_distance": avg_lm_dist,
            "agent_violations": agent_viols,
            # New Stage 1 approved metrics (legacy keys preserved verbatim above)
            "revocation_window_violation_count": adaptation_latency,
            "true_revocation_recovery_steps": int(true_revocation_recovery_steps),
            "restoration_success": float(restoration_success),
            "applicable_violation_rate": float(applicable_violation_rate),
            "discounted_masked_cost": float(discounted_masked_cost),
            "violation_parity": float(violation_parity),
            "coverage_parity": float(coverage_parity),
        }

    @staticmethod
    def compute_cvar_alpha(episode_values: List[float], alpha: float = 0.9) -> float:
        """Compute upper-tail CVaR_alpha (mean of worst ceil((1-alpha)*M) episodes)."""
        if not episode_values:
            return 0.0
        vals = sorted([float(v) for v in episode_values], reverse=True)
        k = max(1, int(np.ceil((1.0 - alpha) * len(vals))))
        return float(np.mean(vals[:k]))
