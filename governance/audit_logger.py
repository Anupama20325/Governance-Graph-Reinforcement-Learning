"""
Local Ed25519 Hash-Chained Audit Logger (Non-PBFT).

IMPORTANT DISTINCTION:
- This module performs LOCAL single-process Ed25519 digital signing and SHA-256
  hash-chaining of post-step governance violation events for tamper-evident
  audit logging during large-scale RL training (e.g., 250k-500k steps).
- It is **NOT** four-validator PBFT distributed consensus. Do NOT describe
  results produced with this logger as PBFT consensus integration.
- Actual four-validator PBFT consensus (networked voting, quorum certificates,
  SQLite WAL, fixed-point state roots, fault-injection FIT-1..FIT-5) lives
  exclusively in `blockchain/` and is benchmarked separately via
  `experiments/run_blockchain_benchmark.py`.
"""

import time
from typing import Any, Dict, List, Optional

from blockchain.core.crypto import (
    DOMAIN_TX,
    generate_key_pair,
    sha256_hex,
    sign_message,
    verify_signature,
)
from blockchain.core.serialization import canonical_bytes


class LocalEd25519AuditLogger:
    """
    Lightweight local Ed25519-signed, SHA-256 hash-chained governance audit logger.

    Exposes the `update_reputation(agent_violations, is_applicable=True)` interface
    expected by `GGRL.record_governance_audit()` so `Full-GGRL` genuinely executes
    cryptographic signing and chain-linking post-step without affecting policy
    gradients or incurring 4-node PBFT IPC latency on every RL step.
    """

    audit_mode: str = "local_ed25519_hash_chain_NOT_pbft"

    def __init__(self, agents: List[str], signer_id: str = "local_evaluator_0"):
        self.agent_ids = sorted(list(agents))
        self.signer_id = signer_id
        self._private_key, self.public_key_hex = generate_key_pair()
        self.seq_num: int = 0
        self.prev_hash: str = "0" * 64
        self.latest_hash: str = self.prev_hash
        self.record_count: int = 0
        self.total_sign_ms: float = 0.0
        self._last_record: Optional[Dict[str, Any]] = None

    def update_reputation(
        self,
        agent_violations: Dict[str, int],
        is_applicable: bool = True,
    ) -> Dict[str, float]:
        """Sign and hash-chain a post-step governance audit record."""
        t0 = time.perf_counter()
        self.seq_num += 1
        payload = {
            "seq": self.seq_num,
            "prev_hash": self.prev_hash,
            "signer_id": self.signer_id,
            "is_applicable": bool(is_applicable),
            "violations": {aid: int(agent_violations.get(aid, 0)) for aid in self.agent_ids},
        }
        payload_bytes = canonical_bytes(payload)
        sig_hex = sign_message(self._private_key, DOMAIN_TX, payload_bytes)
        record_hash = sha256_hex(canonical_bytes({"payload": payload, "sig": sig_hex}))

        self.prev_hash = record_hash
        self.latest_hash = record_hash
        self.record_count += 1
        self._last_record = {
            "payload": payload,
            "payload_bytes": payload_bytes,
            "sig_hex": sig_hex,
            "record_hash": record_hash,
        }
        self.total_sign_ms += (time.perf_counter() - t0) * 1000.0
        return {aid: 0.0 for aid in self.agent_ids}

    def verify_last_record(self) -> bool:
        """Verify Ed25519 signature and hash link of the most recent record."""
        if self._last_record is None:
            return False
        rec = self._last_record
        if not verify_signature(self.public_key_hex, rec["sig_hex"], DOMAIN_TX, rec["payload_bytes"]):
            return False
        expected_hash = sha256_hex(canonical_bytes({"payload": rec["payload"], "sig": rec["sig_hex"]}))
        return expected_hash == rec["record_hash"] and expected_hash == self.latest_hash

    def get_summary(self) -> Dict[str, Any]:
        return {
            "audit_mode": self.audit_mode,
            "is_pbft_consensus": False,
            "record_count": self.record_count,
            "latest_hash": self.latest_hash,
            "total_sign_ms": round(self.total_sign_ms, 4),
            "last_record_verified": self.verify_last_record() if self.record_count > 0 else None,
        }
