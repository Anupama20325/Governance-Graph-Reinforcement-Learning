"""
PBFT Consensus Engine for GGRL Permissioned Blockchain.
Implements Castro & Liskov (1999) 3-phase consensus state machine with
mandatory independent state-root verification and decoupled commit certificates.
"""

import time
import logging
from typing import Dict, List, Optional, Tuple, Set, Any
from cryptography.hazmat.primitives.asymmetric import ed25519

from blockchain.core.models import (
    BlockHeader, CommitCertificate, CommittedBlock, Transaction
)
from blockchain.core.crypto import (
    DOMAIN_PREPREPARE, DOMAIN_PREPARE, DOMAIN_COMMIT,
    DOMAIN_CHECKPOINT, DOMAIN_VIEWCHANGE, DOMAIN_NEWVIEW,
    sign_message, verify_signature
)
from blockchain.core.merkle import compute_merkle_root
from blockchain.core.state import (
    compute_state_root, execute_block_transition, get_initial_state_micro
)
from blockchain.storage.database import LedgerDatabase
from blockchain.consensus.messages import (
    PrePrepareMsg, PrepareMsg, CommitMsg, ViewChangeMsg, NewViewMsg
)

logger = logging.getLogger("PBFT_Engine")


class PBFTSequenceState:
    """Tracks votes and intermediate state for a single sequence number."""

    def __init__(self, sequence_number: int, view_number: int):
        self.sequence_number = sequence_number
        self.view_number = view_number
        self.pre_prepare: Optional[PrePrepareMsg] = None
        self.block_header: Optional[BlockHeader] = None
        self.transactions: List[Transaction] = []
        self.computed_state_micro: Optional[Dict[str, int]] = None
        
        # Prepare votes: validator_id -> signature
        self.prepares: Dict[str, str] = {}
        self.is_prepared: bool = False
        self.sent_prepare: bool = False

        # Commit votes: validator_id -> signature
        self.commits: Dict[str, str] = {}
        self.is_committed: bool = False
        self.sent_commit: bool = False


class PBFTEngine:
    """
    PBFT Consensus Engine running inside a single validator.
    """

    def __init__(
        self,
        validator_id: str,
        private_key: ed25519.Ed25519PrivateKey,
        validator_pubkeys: Dict[str, str],
        evaluator_pubkeys: Dict[str, str],
        db: LedgerDatabase,
        agent_ids: List[str],
        chain_id: str = "ggrl-permissioned-v1",
        f: int = 1
    ):
        self.validator_id = validator_id
        self.private_key = private_key
        self.validator_pubkeys = validator_pubkeys
        self.evaluator_pubkeys = evaluator_pubkeys
        self.db = db
        self.agent_ids = sorted(agent_ids)
        self.chain_id = chain_id
        self.f = f
        self.quorum_size = 2 * f + 1  # 3 out of 4

        self.current_view: int = 0
        self.seq_states: Dict[int, PBFTSequenceState] = {}
        
        # Recover or initialize state
        latest_h, latest_sr, latest_reps = self.db.get_latest_state()
        if latest_h == -1 or not latest_sr:
            # Initialize genesis
            initial_state = get_initial_state_micro(self.agent_ids)
            initial_sr = compute_state_root(initial_state)
            gen_hdr = BlockHeader(
                height=0,
                prev_block_hash="0" * 64,
                merkle_root="0" * 64,
                state_root=initial_sr,
                view_number=0,
                proposer_id="genesis",
                timestamp_micros=0
            )
            gen_cert = CommitCertificate(
                height=0,
                view_number=0,
                block_hash=gen_hdr.digest(),
                signatures={"genesis": "0" * 128}
            )
            gen_block = CommittedBlock(header=gen_hdr, transactions=[], certificate=gen_cert)
            self.db.init_genesis(gen_block, initial_state)
            self.last_committed_height = 0
            self.current_state_micro = initial_state
            self.current_state_root = initial_sr
        else:
            self.last_committed_height = latest_h
            self.current_state_micro = latest_reps
            self.current_state_root = latest_sr

    @property
    def primary_id(self) -> str:
        """Primary for current view: validator_k where k = view % N."""
        sorted_nodes = sorted(self.validator_pubkeys.keys())
        idx = self.current_view % len(sorted_nodes)
        return sorted_nodes[idx]

    def is_primary(self) -> bool:
        return self.validator_id == self.primary_id

    def create_proposal(
        self,
        transactions: List[Transaction]
    ) -> Optional[Tuple[PrePrepareMsg, PrepareMsg]]:
        """
        Invoked by primary to propose a new block for height = last_committed_height + 1.
        Returns (PrePrepareMsg, primary's own PrepareMsg).
        """
        if not self.is_primary():
            return None

        next_seq = self.last_committed_height + 1
        last_block = self.db.get_block(self.last_committed_height)
        prev_hash = last_block.header.digest() if last_block else "0" * 64

        # Compute Merkle root
        merkle_root = compute_merkle_root([tx.to_dict() for tx in transactions])

        # Compute state transition
        next_state = execute_block_transition(
            self.current_state_micro,
            [tx.to_dict() for tx in transactions]
        )
        state_root = compute_state_root(next_state)

        hdr = BlockHeader(
            height=next_seq,
            prev_block_hash=prev_hash,
            merkle_root=merkle_root,
            state_root=state_root,
            view_number=self.current_view,
            proposer_id=self.validator_id,
            timestamp_micros=int(time.time() * 1_000_000)
        )

        pp_msg = PrePrepareMsg(
            view_number=self.current_view,
            sequence_number=next_seq,
            block_header=hdr,
            transactions=transactions,
            proposer_id=self.validator_id
        )
        pp_ctx = pp_msg.context_bytes(self.chain_id)
        pp_msg.signature = sign_message(self.private_key, DOMAIN_PREPREPARE, pp_ctx)

        # Primary's own prepare vote
        p_msg = PrepareMsg(
            view_number=self.current_view,
            sequence_number=next_seq,
            block_hash=hdr.digest(),
            validator_id=self.validator_id
        )
        p_ctx = p_msg.context_bytes(self.chain_id)
        p_msg.signature = sign_message(self.private_key, DOMAIN_PREPARE, p_ctx)

        # Record in local state
        seq_state = PBFTSequenceState(next_seq, self.current_view)
        seq_state.pre_prepare = pp_msg
        seq_state.block_header = hdr
        seq_state.transactions = transactions
        seq_state.computed_state_micro = next_state
        seq_state.prepares[self.validator_id] = p_msg.signature
        seq_state.sent_prepare = True
        self.seq_states[next_seq] = seq_state

        return pp_msg, p_msg

    def handle_pre_prepare(
        self,
        pp_msg: PrePrepareMsg
    ) -> Optional[PrepareMsg]:
        """
        Validate incoming PrePrepare from primary.
        Performs MANDATORY independent state transition verification.
        Returns PrepareMsg if valid, None if rejected.
        """
        seq = pp_msg.sequence_number
        view = pp_msg.view_number
        hdr = pp_msg.block_header

        # 1. View and sequence checks
        if view != self.current_view:
            logger.warning("PrePrepare view mismatch: got %d, current %d", view, self.current_view)
            return None
        if seq != self.last_committed_height + 1:
            logger.warning("PrePrepare seq mismatch: got %d, expected %d", seq, self.last_committed_height + 1)
            return None
        if pp_msg.proposer_id != self.primary_id:
            logger.warning("PrePrepare proposer %s is not current primary %s", pp_msg.proposer_id, self.primary_id)
            return None

        # 2. Proposer signature check
        primary_pubkey = self.validator_pubkeys[self.primary_id]
        if not pp_msg.verify_signature(primary_pubkey, self.chain_id):
            logger.warning("Invalid PrePrepare signature from primary %s", self.primary_id)
            return None

        # 3. Check prev_block_hash
        last_block = self.db.get_block(self.last_committed_height)
        expected_prev_hash = last_block.header.digest() if last_block else "0" * 64
        if hdr.prev_block_hash != expected_prev_hash:
            logger.warning("PrePrepare prev_hash mismatch: got %s, expected %s", hdr.prev_block_hash, expected_prev_hash)
            return None

        # 4. Check Merkle root
        expected_merkle = compute_merkle_root([tx.to_dict() for tx in pp_msg.transactions])
        if hdr.merkle_root != expected_merkle:
            logger.warning("PrePrepare Merkle root mismatch")
            return None

        # 5. Check transactions signatures
        for tx in pp_msg.transactions:
            if tx.evaluator_id not in self.evaluator_pubkeys:
                logger.warning("PrePrepare unknown evaluator in tx: %s", tx.evaluator_id)
                return None
            if not tx.verify_evaluator_signature(self.evaluator_pubkeys[tx.evaluator_id]):
                logger.warning("PrePrepare invalid tx signature in tx nonce %d", tx.nonce)
                return None

        # 6. MANDATORY INDEPENDENT STATE TRANSITION VERIFICATION
        computed_state = execute_block_transition(
            self.current_state_micro,
            [tx.to_dict() for tx in pp_msg.transactions]
        )
        local_state_root = compute_state_root(computed_state)

        if local_state_root != hdr.state_root:
            logger.error(
                "STATE ROOT MISMATCH! Proposer state_root=%s, local computed_root=%s. REJECTING!",
                hdr.state_root, local_state_root
            )
            return None  # MUST NOT multicast Prepare vote!

        # State is verified! Create Prepare vote
        seq_state = self.seq_states.get(seq)
        if seq_state is None:
            seq_state = PBFTSequenceState(seq, view)
            self.seq_states[seq] = seq_state

        seq_state.pre_prepare = pp_msg
        seq_state.block_header = hdr
        seq_state.transactions = pp_msg.transactions
        seq_state.computed_state_micro = computed_state

        p_msg = PrepareMsg(
            view_number=view,
            sequence_number=seq,
            block_hash=hdr.digest(),
            validator_id=self.validator_id
        )
        p_ctx = p_msg.context_bytes(self.chain_id)
        p_msg.signature = sign_message(self.private_key, DOMAIN_PREPARE, p_ctx)

        seq_state.prepares[self.validator_id] = p_msg.signature
        seq_state.sent_prepare = True

        return p_msg

    def handle_prepare(
        self,
        p_msg: PrepareMsg
    ) -> Optional[CommitMsg]:
        """
        Record Prepare vote from validator.
        When prepared quorum (2f+1=3) is reached, generate and return CommitMsg.
        """
        seq = p_msg.sequence_number
        view = p_msg.view_number
        vid = p_msg.validator_id

        if view != self.current_view:
            return None
        if vid not in self.validator_pubkeys:
            return None
        if not p_msg.verify_signature(self.validator_pubkeys[vid], self.chain_id):
            logger.warning("Invalid Prepare signature from %s", vid)
            return None

        seq_state = self.seq_states.get(seq)
        if not seq_state or not seq_state.block_header:
            # Buffer vote if header not yet received
            if not seq_state:
                seq_state = PBFTSequenceState(seq, view)
                self.seq_states[seq] = seq_state
            seq_state.prepares[vid] = p_msg.signature
            return None

        if p_msg.block_hash != seq_state.block_header.digest():
            logger.warning("Prepare block_hash mismatch from %s", vid)
            return None

        seq_state.prepares[vid] = p_msg.signature

        # Check if Prepared threshold reached (2f+1 = 3)
        if len(seq_state.prepares) >= self.quorum_size and not seq_state.sent_commit:
            seq_state.is_prepared = True
            seq_state.sent_commit = True

            c_msg = CommitMsg(
                view_number=view,
                sequence_number=seq,
                block_hash=seq_state.block_header.digest(),
                validator_id=self.validator_id
            )
            c_ctx = c_msg.context_bytes(self.chain_id)
            c_msg.signature = sign_message(self.private_key, DOMAIN_COMMIT, c_ctx)
            seq_state.commits[self.validator_id] = c_msg.signature
            return c_msg

        return None

    def handle_commit(
        self,
        c_msg: CommitMsg
    ) -> Optional[CommittedBlock]:
        """
        Record Commit vote from validator.
        When committed quorum (2f+1=3) is reached, commit block to DB and update state.
        Returns CommittedBlock if just committed, None otherwise.
        """
        seq = c_msg.sequence_number
        view = c_msg.view_number
        vid = c_msg.validator_id

        if view != self.current_view:
            return None
        if vid not in self.validator_pubkeys:
            return None
        if not c_msg.verify_signature(self.validator_pubkeys[vid], self.chain_id):
            logger.warning("Invalid Commit signature from %s", vid)
            return None

        seq_state = self.seq_states.get(seq)
        if not seq_state or not seq_state.block_header:
            if not seq_state:
                seq_state = PBFTSequenceState(seq, view)
                self.seq_states[seq] = seq_state
            seq_state.commits[vid] = c_msg.signature
            return None

        if c_msg.block_hash != seq_state.block_header.digest():
            logger.warning("Commit block_hash mismatch from %s", vid)
            return None

        seq_state.commits[vid] = c_msg.signature

        # Check if Committed threshold reached (2f+1 = 3)
        if len(seq_state.commits) >= self.quorum_size and not seq_state.is_committed:
            seq_state.is_committed = True

            cert = CommitCertificate(
                height=seq,
                view_number=view,
                block_hash=seq_state.block_header.digest(),
                signatures=dict(seq_state.commits)
            )

            committed_block = CommittedBlock(
                header=seq_state.block_header,
                transactions=seq_state.transactions,
                certificate=cert
            )

            # Atomic database commit
            self.db.commit_block(committed_block, seq_state.computed_state_micro)

            # Advance in-memory state
            self.last_committed_height = seq
            self.current_state_micro = seq_state.computed_state_micro
            self.current_state_root = seq_state.block_header.state_root

            logger.info("Committed block %d, block_hash=%s, state_root=%s", seq, cert.block_hash[:16], self.current_state_root[:16])
            return committed_block

        return None

    def initiate_view_change(self) -> ViewChangeMsg:
        """Initiate view change to current_view + 1."""
        new_v = self.current_view + 1
        last_ckpt = 0  # In prototype, sequence 0 is baseline checkpoint
        
        # Collect prepared proofs
        prepared_proofs = []
        for seq, sstate in self.seq_states.items():
            if sstate.is_prepared and sstate.block_header:
                prepared_proofs.append({
                    "sequence_number": seq,
                    "view_number": sstate.view_number,
                    "block_header": sstate.block_header.to_dict(),
                    "prepares": sstate.prepares
                })

        vc_msg = ViewChangeMsg(
            new_view=new_v,
            last_checkpoint_seq=last_ckpt,
            checkpoint_signatures={},
            prepared_proofs=prepared_proofs,
            validator_id=self.validator_id
        )
        ctx = vc_msg.context_bytes(self.chain_id)
        vc_msg.signature = sign_message(self.private_key, DOMAIN_VIEWCHANGE, ctx)
        return vc_msg

    def sync_from_blocks(self, blocks: List[CommittedBlock]) -> int:
        """
        Catch-up synchronization for recovering nodes.
        Verifies commit certificates, chains block hashes, executes state transitions,
        and commits to database. Returns count of new blocks committed.
        """
        committed_count = 0
        for block in sorted(blocks, key=lambda b: b.header.height):
            if block.header.height <= self.last_committed_height:
                continue

            # Verify block height is contiguous
            if block.header.height != self.last_committed_height + 1:
                logger.error("Non-contiguous sync block height: got %d, expected %d", block.header.height, self.last_committed_height + 1)
                break

            # Verify commit certificate quorum
            if not block.certificate.verify_quorum(self.validator_pubkeys, threshold=self.quorum_size, chain_id=self.chain_id):
                logger.error("Sync block %d has invalid commit certificate", block.header.height)
                break

            # Verify prev_block_hash
            last_b = self.db.get_block(self.last_committed_height)
            expected_prev = last_b.header.digest() if last_b else "0" * 64
            if block.header.prev_block_hash != expected_prev:
                logger.error("Sync block %d prev_block_hash mismatch", block.header.height)
                break

            # Verify Merkle root
            computed_mr = compute_merkle_root([tx.to_dict() for tx in block.transactions])
            if block.header.merkle_root != computed_mr:
                logger.error("Sync block %d Merkle root mismatch", block.header.height)
                break

            # Execute state transition
            computed_state = execute_block_transition(
                self.current_state_micro,
                [tx.to_dict() for tx in block.transactions]
            )
            computed_sr = compute_state_root(computed_state)
            if block.header.state_root != computed_sr:
                logger.error("Sync block %d state_root mismatch", block.header.height)
                break

            # All checks pass -> commit to DB
            self.db.commit_block(block, computed_state)
            self.last_committed_height = block.header.height
            self.current_state_micro = computed_state
            self.current_state_root = computed_sr
            committed_count += 1

        return committed_count

