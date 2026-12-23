"""
Mempool and Evaluator Nonce Tracking for GGRL Blockchain.
Enforces contiguous monotonic nonces and Ed25519 signature validation.
"""

from typing import Dict, List, Optional, Set, Tuple
import time
from blockchain.core.models import Transaction


class Mempool:
    """
    Transaction pool with replay protection and orphan buffering.
    """

    def __init__(self, evaluator_pubkeys: Dict[str, str], orphan_ttl_seconds: float = 2.0):
        self.evaluator_pubkeys = evaluator_pubkeys
        self.orphan_ttl_seconds = orphan_ttl_seconds
        
        # Valid transactions ready for proposal: evaluator_id -> list of txs
        self.pending_txs: List[Transaction] = []
        
        # Orphan pool: (evaluator_id, nonce) -> (Transaction, arrival_time)
        self.orphan_pool: Dict[tuple, tuple] = {}
        
        # Tracking set of committed tx_ids to prevent re-admission
        self.committed_tx_ids: Set[str] = set()

    def add_committed_tx_id(self, tx_id: str) -> None:
        self.committed_tx_ids.add(tx_id)

    def admit_transaction(
        self,
        tx: Transaction,
        last_committed_nonce: int
    ) -> Tuple[bool, str]:
        """
        Admit incoming evaluator transaction.
        Returns (success: bool, reason: str).
        """
        # 1. Check evaluator registry
        if tx.evaluator_id not in self.evaluator_pubkeys:
            return False, f"Unknown evaluator_id: {tx.evaluator_id}"

        # 2. Check duplicate tx_id
        tx_hash = tx.tx_id()
        if tx_hash in self.committed_tx_ids:
            return False, f"Transaction already committed: {tx_hash}"

        # 3. Verify Ed25519 signature
        pubkey_hex = self.evaluator_pubkeys[tx.evaluator_id]
        if not tx.verify_evaluator_signature(pubkey_hex):
            return False, "Invalid evaluator Ed25519 signature"

        # 4. Check nonce monotonicity
        expected_nonce = last_committed_nonce + 1
        if tx.nonce < expected_nonce:
            return False, f"Replayed nonce: received {tx.nonce}, committed is {last_committed_nonce}"
        elif tx.nonce > expected_nonce:
            # Buffer in orphan pool
            self.orphan_pool[(tx.evaluator_id, tx.nonce)] = (tx, time.time())
            return False, f"Future nonce buffered as orphan: received {tx.nonce}, expected {expected_nonce}"

        # 5. Nonce is exactly expected_nonce
        self.pending_txs.append(tx)
        
        # Check if any orphans can now be admitted
        next_n = tx.nonce + 1
        while (tx.evaluator_id, next_n) in self.orphan_pool:
            orphan_tx, arr_time = self.orphan_pool.pop((tx.evaluator_id, next_n))
            if time.time() - arr_time <= self.orphan_ttl_seconds:
                self.pending_txs.append(orphan_tx)
                next_n += 1
            else:
                break

        return True, "Admitted"

    def get_batch(self, max_batch_size: int = 100) -> List[Transaction]:
        """Pop up to max_batch_size pending transactions."""
        batch = self.pending_txs[:max_batch_size]
        self.pending_txs = self.pending_txs[max_batch_size:]
        return batch

    def prune_orphans(self) -> None:
        """Discard expired orphans."""
        now = time.time()
        expired = [k for k, (_, t) in self.orphan_pool.items() if now - t > self.orphan_ttl_seconds]
        for k in expired:
            del self.orphan_pool[k]

    def has_pending(self) -> bool:
        return len(self.pending_txs) > 0
