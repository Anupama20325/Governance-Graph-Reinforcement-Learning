"""
Deterministic Integer Micro-Unit Reputation State Machine.
Executes purely on 64-bit integers with zero floating-point representation drift.
Scale: S = 1,000,000 (1.0 = 1,000,000 micro-units).
"""

from typing import Dict, List, Any
import hashlib
from blockchain.core.serialization import canonical_bytes

# Micro-unit constants matching governance/reputation.py exactly
SCALE = 1_000_000
INITIAL_REP_MICRO = 1_000_000      # 1.00
PENALTY_MICRO = 100_000            # 0.10
BONUS_MICRO = 20_000               # 0.02
MIN_REP_MICRO = 0                  # 0.00
MAX_REP_MICRO = 2_000_000          # 2.00
DECAY_NUM = 995
DECAY_DENOM = 1000                 # 0.995 = 995/1000


def get_initial_state_micro(agent_ids: List[str]) -> Dict[str, int]:
    """Return initial state dictionary mapping agent string IDs to 1,000,000 micro-units."""
    return {aid: INITIAL_REP_MICRO for aid in sorted(agent_ids)}


def compute_state_root(state_micro: Dict[str, int]) -> str:
    """Compute SHA-256 state root hex digest of canonical serialized integer dictionary."""
    return hashlib.sha256(canonical_bytes(state_micro)).hexdigest()


def execute_step_transition(
    current_state_micro: Dict[str, int],
    agent_violations: Dict[str, int],
    is_applicable: bool = True
) -> Dict[str, int]:
    """
    Execute single step reputation state update on integer micro-units.
    Matches ReputationLedger.update_reputation() ground truth arithmetic.
    """
    if not is_applicable:
        return current_state_micro.copy()

    new_state: Dict[str, int] = {}
    for aid, r_curr in sorted(current_state_micro.items()):
        # Integer decay towards baseline 1_000_000 with half-up rounding:
        # drifted = (995 * r_curr + 5 * 1_000_000 + 500) // 1000
        drifted = (DECAY_NUM * r_curr + (DECAY_DENOM - DECAY_NUM) * INITIAL_REP_MICRO + 500) // DECAY_DENOM

        viol = agent_violations.get(aid, 0)
        if viol > 0:
            r_next = max(MIN_REP_MICRO, drifted - PENALTY_MICRO)
        else:
            r_next = min(MAX_REP_MICRO, drifted + BONUS_MICRO)

        new_state[aid] = int(r_next)

    return new_state


def execute_block_transition(
    current_state_micro: Dict[str, int],
    transactions: List[Dict[str, Any]]
) -> Dict[str, int]:
    """
    Execute deterministic transitions for all transactions in a block sequentially.
    """
    state = current_state_micro.copy()
    for tx in transactions:
        events = tx.get("events", [])
        is_applicable = bool(tx.get("is_applicable", True))
        
        # Build agent_violations dict
        agent_viols = {}
        for ev in events:
            aid = str(ev["agent_id"])
            viol = int(ev.get("violation", 0))
            agent_viols[aid] = viol

        state = execute_step_transition(state, agent_viols, is_applicable=is_applicable)

    return state


def micro_to_float_dict(state_micro: Dict[str, int]) -> Dict[str, float]:
    """Convert integer micro-units to standard float dictionary for GNN tensor inputs."""
    return {aid: val / float(SCALE) for aid, val in state_micro.items()}


def float_to_micro_dict(state_float: Dict[str, float]) -> Dict[str, int]:
    """Convert float dictionary to integer micro-units."""
    return {aid: int(round(val * SCALE)) for aid, val in state_float.items()}

