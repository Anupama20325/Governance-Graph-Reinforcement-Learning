"""
PBFT Protocol Messages with Cryptographic Domain Separation for GGRL.
Castro & Liskov (1999) compliant message definitions.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
import hashlib

from blockchain.core.models import BlockHeader, Transaction
from blockchain.core.crypto import (
    DOMAIN_PREPREPARE, DOMAIN_PREPARE, DOMAIN_COMMIT,
    DOMAIN_CHECKPOINT, DOMAIN_VIEWCHANGE, DOMAIN_NEWVIEW,
    verify_signature, sign_message
)
from blockchain.core.serialization import canonical_bytes


@dataclass
class PrePrepareMsg:
    view_number: int
    sequence_number: int
    block_header: BlockHeader
    transactions: List[Transaction]
    proposer_id: str
    signature: str = ""

    def context_bytes(self, chain_id: str = "ggrl-permissioned-v1") -> bytes:
        v_bytes = self.view_number.to_bytes(8, "big")
        n_bytes = self.sequence_number.to_bytes(8, "big")
        bh_bytes = bytes.fromhex(self.block_header.digest())
        return chain_id.encode("utf-8") + v_bytes + n_bytes + bh_bytes + self.proposer_id.encode("utf-8")

    def verify_signature(self, proposer_pubkey_hex: str, chain_id: str = "ggrl-permissioned-v1") -> bool:
        return verify_signature(
            public_key_hex=proposer_pubkey_hex,
            signature_hex=self.signature,
            domain_tag=DOMAIN_PREPREPARE,
            context_bytes=self.context_bytes(chain_id)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "PREPREPARE",
            "view_number": self.view_number,
            "sequence_number": self.sequence_number,
            "block_header": self.block_header.to_dict(),
            "transactions": [t.to_dict() for t in self.transactions],
            "proposer_id": self.proposer_id,
            "signature": self.signature
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PrePrepareMsg":
        hdr = BlockHeader.from_dict(d["block_header"])
        txs = [Transaction.from_dict(t) for t in d["transactions"]]
        return cls(
            view_number=int(d["view_number"]),
            sequence_number=int(d["sequence_number"]),
            block_header=hdr,
            transactions=txs,
            proposer_id=str(d["proposer_id"]),
            signature=str(d.get("signature", ""))
        )


@dataclass
class PrepareMsg:
    view_number: int
    sequence_number: int
    block_hash: str
    validator_id: str
    signature: str = ""

    def context_bytes(self, chain_id: str = "ggrl-permissioned-v1") -> bytes:
        v_bytes = self.view_number.to_bytes(8, "big")
        n_bytes = self.sequence_number.to_bytes(8, "big")
        bh_bytes = bytes.fromhex(self.block_hash)
        return chain_id.encode("utf-8") + v_bytes + n_bytes + bh_bytes + self.validator_id.encode("utf-8")

    def verify_signature(self, validator_pubkey_hex: str, chain_id: str = "ggrl-permissioned-v1") -> bool:
        return verify_signature(
            public_key_hex=validator_pubkey_hex,
            signature_hex=self.signature,
            domain_tag=DOMAIN_PREPARE,
            context_bytes=self.context_bytes(chain_id)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "PREPARE",
            "view_number": self.view_number,
            "sequence_number": self.sequence_number,
            "block_hash": self.block_hash,
            "validator_id": self.validator_id,
            "signature": self.signature
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PrepareMsg":
        return cls(
            view_number=int(d["view_number"]),
            sequence_number=int(d["sequence_number"]),
            block_hash=str(d["block_hash"]),
            validator_id=str(d["validator_id"]),
            signature=str(d.get("signature", ""))
        )


@dataclass
class CommitMsg:
    view_number: int
    sequence_number: int
    block_hash: str
    validator_id: str
    signature: str = ""

    def context_bytes(self, chain_id: str = "ggrl-permissioned-v1") -> bytes:
        v_bytes = self.view_number.to_bytes(8, "big")
        n_bytes = self.sequence_number.to_bytes(8, "big")
        bh_bytes = bytes.fromhex(self.block_hash)
        return chain_id.encode("utf-8") + v_bytes + n_bytes + bh_bytes + self.validator_id.encode("utf-8")

    def verify_signature(self, validator_pubkey_hex: str, chain_id: str = "ggrl-permissioned-v1") -> bool:
        return verify_signature(
            public_key_hex=validator_pubkey_hex,
            signature_hex=self.signature,
            domain_tag=DOMAIN_COMMIT,
            context_bytes=self.context_bytes(chain_id)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "COMMIT",
            "view_number": self.view_number,
            "sequence_number": self.sequence_number,
            "block_hash": self.block_hash,
            "validator_id": self.validator_id,
            "signature": self.signature
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CommitMsg":
        return cls(
            view_number=int(d["view_number"]),
            sequence_number=int(d["sequence_number"]),
            block_hash=str(d["block_hash"]),
            validator_id=str(d["validator_id"]),
            signature=str(d.get("signature", ""))
        )


@dataclass
class CheckpointMsg:
    sequence_number: int
    block_hash: str
    state_root: str
    validator_id: str
    signature: str = ""

    def context_bytes(self, chain_id: str = "ggrl-permissioned-v1") -> bytes:
        n_bytes = self.sequence_number.to_bytes(8, "big")
        bh_bytes = bytes.fromhex(self.block_hash)
        sr_bytes = bytes.fromhex(self.state_root)
        return chain_id.encode("utf-8") + n_bytes + bh_bytes + sr_bytes + self.validator_id.encode("utf-8")

    def verify_signature(self, validator_pubkey_hex: str, chain_id: str = "ggrl-permissioned-v1") -> bool:
        return verify_signature(
            public_key_hex=validator_pubkey_hex,
            signature_hex=self.signature,
            domain_tag=DOMAIN_CHECKPOINT,
            context_bytes=self.context_bytes(chain_id)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "CHECKPOINT",
            "sequence_number": self.sequence_number,
            "block_hash": self.block_hash,
            "state_root": self.state_root,
            "validator_id": self.validator_id,
            "signature": self.signature
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CheckpointMsg":
        return cls(
            sequence_number=int(d["sequence_number"]),
            block_hash=str(d["block_hash"]),
            state_root=str(d["state_root"]),
            validator_id=str(d["validator_id"]),
            signature=str(d.get("signature", ""))
        )


@dataclass
class ViewChangeMsg:
    new_view: int
    last_checkpoint_seq: int
    checkpoint_signatures: Dict[str, str]
    prepared_proofs: List[Dict[str, Any]]
    validator_id: str
    signature: str = ""

    def context_bytes(self, chain_id: str = "ggrl-permissioned-v1") -> bytes:
        nv_bytes = self.new_view.to_bytes(8, "big")
        cp_bytes = self.last_checkpoint_seq.to_bytes(8, "big")
        proofs_hash = hashlib.sha256(canonical_bytes(self.prepared_proofs)).digest()
        return chain_id.encode("utf-8") + nv_bytes + cp_bytes + proofs_hash + self.validator_id.encode("utf-8")

    def verify_signature(self, validator_pubkey_hex: str, chain_id: str = "ggrl-permissioned-v1") -> bool:
        return verify_signature(
            public_key_hex=validator_pubkey_hex,
            signature_hex=self.signature,
            domain_tag=DOMAIN_VIEWCHANGE,
            context_bytes=self.context_bytes(chain_id)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "VIEWCHANGE",
            "new_view": self.new_view,
            "last_checkpoint_seq": self.last_checkpoint_seq,
            "checkpoint_signatures": self.checkpoint_signatures,
            "prepared_proofs": self.prepared_proofs,
            "validator_id": self.validator_id,
            "signature": self.signature
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ViewChangeMsg":
        return cls(
            new_view=int(d["new_view"]),
            last_checkpoint_seq=int(d["last_checkpoint_seq"]),
            checkpoint_signatures=dict(d.get("checkpoint_signatures", {})),
            prepared_proofs=list(d.get("prepared_proofs", [])),
            validator_id=str(d["validator_id"]),
            signature=str(d.get("signature", ""))
        )


@dataclass
class NewViewMsg:
    new_view: int
    view_change_msgs: List[Dict[str, Any]]
    pre_prepares: List[Dict[str, Any]]
    primary_id: str
    signature: str = ""

    def context_bytes(self, chain_id: str = "ggrl-permissioned-v1") -> bytes:
        nv_bytes = self.new_view.to_bytes(8, "big")
        vc_hash = hashlib.sha256(canonical_bytes(self.view_change_msgs)).digest()
        pp_hash = hashlib.sha256(canonical_bytes(self.pre_prepares)).digest()
        return chain_id.encode("utf-8") + nv_bytes + vc_hash + pp_hash + self.primary_id.encode("utf-8")

    def verify_signature(self, primary_pubkey_hex: str, chain_id: str = "ggrl-permissioned-v1") -> bool:
        return verify_signature(
            public_key_hex=primary_pubkey_hex,
            signature_hex=self.signature,
            domain_tag=DOMAIN_NEWVIEW,
            context_bytes=self.context_bytes(chain_id)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "NEWVIEW",
            "new_view": self.new_view,
            "view_change_msgs": self.view_change_msgs,
            "pre_prepares": self.pre_prepares,
            "primary_id": self.primary_id,
            "signature": self.signature
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "NewViewMsg":
        return cls(
            new_view=int(d["new_view"]),
            view_change_msgs=list(d.get("view_change_msgs", [])),
            pre_prepares=list(d.get("pre_prepares", [])),
            primary_id=str(d["primary_id"]),
            signature=str(d.get("signature", ""))
        )


@dataclass
class SyncRequestMsg:
    from_height: int
    validator_id: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "SYNC_REQUEST",
            "from_height": self.from_height,
            "validator_id": self.validator_id
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SyncRequestMsg":
        return cls(from_height=int(d["from_height"]), validator_id=str(d["validator_id"]))


@dataclass
class SyncResponseMsg:
    blocks: List[Dict[str, Any]]
    validator_id: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "SYNC_RESPONSE",
            "blocks": self.blocks,
            "validator_id": self.validator_id
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SyncResponseMsg":
        return cls(blocks=list(d.get("blocks", [])), validator_id=str(d["validator_id"]))

