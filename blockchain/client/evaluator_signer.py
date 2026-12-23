"""
Evaluator Cryptographic Signer for GGRL Blockchain.
Maintains monotonic transaction nonces and signs governance evaluation records using Ed25519.
"""

import time
from typing import Dict, List, Any
from cryptography.hazmat.primitives.asymmetric import ed25519

from blockchain.core.models import Transaction
from blockchain.core.crypto import DOMAIN_TX, sign_message, public_key_to_hex


class EvaluatorSigner:
    """
    Evaluator signing identity for submitting transactions to the blockchain committee.
    """

    def __init__(
        self,
        evaluator_id: str,
        private_key: ed25519.Ed25519PrivateKey,
        chain_id: str = "ggrl-permissioned-v1"
    ):
        self.evaluator_id = evaluator_id
        self.private_key = private_key
        self.public_key_hex = public_key_to_hex(private_key.public_key())
        self.chain_id = chain_id
        self._nonce: int = 0

    @property
    def current_nonce(self) -> int:
        return self._nonce

    def set_nonce(self, nonce: int) -> None:
        self._nonce = nonce

    def sign_evaluation(
        self,
        agent_violations: Dict[str, int],
        is_applicable: bool = True
    ) -> Transaction:
        """
        Create and sign a Transaction with monotonic nonce.
        """
        self._nonce += 1
        now_micros = int(time.time() * 1_000_000)

        events = [
            {"agent_id": aid, "violation": int(viol)}
            for aid, viol in sorted(agent_violations.items())
        ]

        tx = Transaction(
            evaluator_id=self.evaluator_id,
            nonce=self._nonce,
            chain_id=self.chain_id,
            timestamp_micros=now_micros,
            events=events,
            is_applicable=is_applicable
        )

        ctx = tx.context_bytes()
        tx.signature = sign_message(self.private_key, DOMAIN_TX, ctx)
        return tx

