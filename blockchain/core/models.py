"""
Data Models for GGRL Permissioned Blockchain.
Includes Transaction, BlockHeader, CommitCertificate, and CommittedBlock.
Decouples BlockHeader from CommitCertificate to eliminate circular hash dependencies.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import hashlib

from blockchain.core.serialization import canonical_bytes, canonical_json
from blockchain.core.crypto import DOMAIN_TX, DOMAIN_COMMIT, verify_signature, sha256_hex


@dataclass
class Transaction:
    evaluator_id: str
    nonce: int
    chain_id: str
    timestamp_micros: int
    events: List[Dict[str, Any]]
    is_applicable: bool
    signature: str = ""

    def payload_dict(self) -> Dict[str, Any]:
        """Canonical dictionary of payload fields covered by signature."""
        return {
            "events": self.events,
            "is_applicable": 1 if self.is_applicable else 0,
            "timestamp_micros": self.timestamp_micros
        }

    def context_bytes(self) -> bytes:
        """
        Context bytes for evaluator signature:
        chain_id.encode() || nonce (8 bytes big endian) || payload_digest (32 bytes) || evaluator_id.encode()
        """
        payload_digest = hashlib.sha256(canonical_bytes(self.payload_dict())).digest()
        nonce_bytes = self.nonce.to_bytes(8, byteorder="big", signed=False)
        return self.chain_id.encode("utf-8") + nonce_bytes + payload_digest + self.evaluator_id.encode("utf-8")

    def tx_id(self) -> str:
        """Deterministic transaction hash."""
        return hashlib.sha256(canonical_bytes(self.to_dict())).hexdigest()

    def verify_evaluator_signature(self, evaluator_pubkey_hex: str) -> bool:
        """Verify the transaction's Ed25519 signature."""
        if not self.signature:
            return False
        return verify_signature(
            public_key_hex=evaluator_pubkey_hex,
            signature_hex=self.signature,
            domain_tag=DOMAIN_TX,
            context_bytes=self.context_bytes()
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evaluator_id": self.evaluator_id,
            "nonce": self.nonce,
            "chain_id": self.chain_id,
            "timestamp_micros": self.timestamp_micros,
            "events": self.events,
            "is_applicable": 1 if self.is_applicable else 0,
            "signature": self.signature
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Transaction":
        return cls(
            evaluator_id=str(d["evaluator_id"]),
            nonce=int(d["nonce"]),
            chain_id=str(d["chain_id"]),
            timestamp_micros=int(d["timestamp_micros"]),
            events=list(d.get("events", [])),
            is_applicable=bool(d.get("is_applicable", 1)),
            signature=str(d.get("signature", ""))
        )


@dataclass
class BlockHeader:
    height: int
    prev_block_hash: str
    merkle_root: str
    state_root: str
    view_number: int
    proposer_id: str
    timestamp_micros: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "height": self.height,
            "prev_block_hash": self.prev_block_hash,
            "merkle_root": self.merkle_root,
            "state_root": self.state_root,
            "view_number": self.view_number,
            "proposer_id": self.proposer_id,
            "timestamp_micros": self.timestamp_micros
        }

    def digest(self) -> str:
        """SHA-256 hex digest of canonically serialized header."""
        return hashlib.sha256(canonical_bytes(self.to_dict())).hexdigest()

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BlockHeader":
        return cls(
            height=int(d["height"]),
            prev_block_hash=str(d["prev_block_hash"]),
            merkle_root=str(d["merkle_root"]),
            state_root=str(d["state_root"]),
            view_number=int(d["view_number"]),
            proposer_id=str(d["proposer_id"]),
            timestamp_micros=int(d["timestamp_micros"])
        )


@dataclass
class CommitCertificate:
    height: int
    view_number: int
    block_hash: str
    signatures: Dict[str, str] = field(default_factory=dict)  # validator_id -> sig_hex

    def context_bytes(self, validator_id: str, chain_id: str = "ggrl-permissioned-v1") -> bytes:
        """
        Commit context bytes:
        chain_id.encode() || view (8 bytes) || height (8 bytes) || block_hash_bytes (32 bytes) || validator_id.encode()
        """
        v_bytes = self.view_number.to_bytes(8, byteorder="big", signed=False)
        h_bytes = self.height.to_bytes(8, byteorder="big", signed=False)
        bh_bytes = bytes.fromhex(self.block_hash)
        return chain_id.encode("utf-8") + v_bytes + h_bytes + bh_bytes + validator_id.encode("utf-8")

    def verify_quorum(
        self,
        validator_pubkeys: Dict[str, str],
        threshold: int = 3,
        chain_id: str = "ggrl-permissioned-v1"
    ) -> bool:
        """
        Verify that certificate contains at least threshold valid signatures from known validators.
        """
        valid_count = 0
        for vid, sig_hex in self.signatures.items():
            if vid not in validator_pubkeys:
                continue
            pub_hex = validator_pubkeys[vid]
            ctx = self.context_bytes(vid, chain_id=chain_id)
            if verify_signature(pub_hex, sig_hex, DOMAIN_COMMIT, ctx):
                valid_count += 1
        return valid_count >= threshold

    def to_dict(self) -> Dict[str, Any]:
        return {
            "height": self.height,
            "view_number": self.view_number,
            "block_hash": self.block_hash,
            "signatures": self.signatures
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CommitCertificate":
        return cls(
            height=int(d["height"]),
            view_number=int(d["view_number"]),
            block_hash=str(d["block_hash"]),
            signatures=dict(d.get("signatures", {}))
        )


@dataclass
class CommittedBlock:
    header: BlockHeader
    transactions: List[Transaction]
    certificate: CommitCertificate

    def to_dict(self) -> Dict[str, Any]:
        return {
            "header": self.header.to_dict(),
            "transactions": [tx.to_dict() for tx in self.transactions],
            "certificate": self.certificate.to_dict()
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CommittedBlock":
        header = BlockHeader.from_dict(d["header"])
        transactions = [Transaction.from_dict(t) for t in d["transactions"]]
        certificate = CommitCertificate.from_dict(d["certificate"])
        return cls(header=header, transactions=transactions, certificate=certificate)

