"""
GGRL Balanced Binary Merkle Tree (GBMT-v1).
Deterministic Merkle tree with domain separation:
- Leaf prefix: 0x00
- Internal node prefix: 0x01
- Odd leaf padding: Duplicate final leaf hash
"""

import hashlib
from typing import List, Any
from blockchain.core.serialization import canonical_bytes


def hash_leaf(tx_data: Any) -> bytes:
    """Compute leaf digest: SHA256(0x00 || canonical_bytes(tx_data))."""
    payload = b"\x00" + canonical_bytes(tx_data)
    return hashlib.sha256(payload).digest()


def hash_internal(left: bytes, right: bytes) -> bytes:
    """Compute internal node digest: SHA256(0x01 || left || right)."""
    payload = b"\x01" + left + right
    return hashlib.sha256(payload).digest()


def compute_merkle_root(transactions: List[Any]) -> str:
    """
    Compute 64-char hex Merkle root for a list of transactions using GBMT-v1.
    If empty, returns 64 zeros.
    """
    if not transactions:
        return "0" * 64

    # 1. Compute leaf hashes
    current_level: List[bytes] = [hash_leaf(tx) for tx in transactions]

    # 2. Iteratively compute parent levels
    while len(current_level) > 1:
        if len(current_level) % 2 == 1:
            # Duplicate final leaf to balance tree
            current_level.append(current_level[-1])

        next_level: List[bytes] = []
        for i in range(0, len(current_level), 2):
            parent = hash_internal(current_level[i], current_level[i + 1])
            next_level.append(parent)

        current_level = next_level

    return current_level[0].hex()

