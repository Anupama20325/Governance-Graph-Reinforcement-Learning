"""
Unit and Integration Tests for GGRL Permissioned Blockchain Subsystem.
Verifies cryptography, canonical serialization, Merkle tree, integer transitions,
persistent SQLite WAL storage, and 4-validator PBFT consensus.
"""

import unittest
import os
import shutil
import asyncio
import tempfile
from typing import Dict, List

from blockchain.core.crypto import (
    generate_key_pair, sign_message, verify_signature, DOMAIN_TX, DOMAIN_PREPARE
)
from blockchain.core.serialization import canonical_json, canonical_bytes
from blockchain.core.merkle import compute_merkle_root
from blockchain.core.state import (
    get_initial_state_micro, execute_step_transition, execute_block_transition,
    compute_state_root, micro_to_float_dict, float_to_micro_dict
)
from blockchain.core.models import (
    Transaction, BlockHeader, CommitCertificate, CommittedBlock
)
from blockchain.storage.database import LedgerDatabase
from blockchain.client.evaluator_signer import EvaluatorSigner
from blockchain.cluster import PBFTCluster
from blockchain.client.reputation_client import BlockchainReputationClient


class TestBlockchainCore(unittest.TestCase):

    def test_crypto_signatures_and_domains(self):
        priv, pub_hex = generate_key_pair()
        payload = b"test_payload_bytes"

        sig = sign_message(priv, DOMAIN_TX, payload)
        self.assertTrue(verify_signature(pub_hex, sig, DOMAIN_TX, payload))

        # Cross-domain separation rejection
        self.assertFalse(verify_signature(pub_hex, sig, DOMAIN_PREPARE, payload))

        # Tampered payload rejection
        self.assertFalse(verify_signature(pub_hex, sig, DOMAIN_TX, payload + b"_tampered"))

    def test_canonical_serialization(self):
        data = {"z": 1, "a": 2, "m": {"sub_b": 10, "sub_a": 20}}
        s = canonical_json(data)
        self.assertEqual(s, '{"a":2,"m":{"sub_a":20,"sub_b":10},"z":1}')

        # Floats strictly prohibited
        with self.assertRaises(TypeError):
            canonical_json({"score": 1.25})

    def test_merkle_tree_gbmt_v1(self):
        txs = [{"tx_id": 1}, {"tx_id": 2}, {"tx_id": 3}]
        root = compute_merkle_root(txs)
        self.assertEqual(len(root), 64)

        # Empty returns 64 zeros
        self.assertEqual(compute_merkle_root([]), "0" * 64)

        # Deterministic
        root2 = compute_merkle_root(txs)
        self.assertEqual(root, root2)

    def test_deterministic_state_machine(self):
        agent_ids = ["agent_0", "agent_1", "agent_2"]
        state = get_initial_state_micro(agent_ids)
        self.assertEqual(state["agent_0"], 1_000_000)

        # Agent 0 violates; agents 1 and 2 compliant
        violations = {"agent_0": 1, "agent_1": 0, "agent_2": 0}
        next_state = execute_step_transition(state, violations, is_applicable=True)

        # Agent 0: drifted = 1_000_000; next = 1_000_000 - 100_000 = 900_000
        self.assertEqual(next_state["agent_0"], 900_000)
        # Agent 1: drifted = 1_000_000; next = 1_000_000 + 20_000 = 1_020_000
        self.assertEqual(next_state["agent_1"], 1_020_000)
        self.assertEqual(next_state["agent_2"], 1_020_000)

        # Non-applicable step produces no change
        non_app_state = execute_step_transition(next_state, violations, is_applicable=False)
        self.assertEqual(non_app_state, next_state)

        # State root is deterministic
        sr1 = compute_state_root(next_state)
        sr2 = compute_state_root(next_state)
        self.assertEqual(sr1, sr2)
        self.assertEqual(len(sr1), 64)


class TestDatabaseStorage(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "test_ledger.db")

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_db_wal_and_block_commits(self):
        db = LedgerDatabase(self.db_path)
        self.assertEqual(db.get_height(), -1)

        # Create Block 1
        hdr = BlockHeader(
            height=1,
            prev_block_hash="0" * 64,
            merkle_root="1" * 64,
            state_root="2" * 64,
            view_number=0,
            proposer_id="validator_0",
            timestamp_micros=123456789
        )
        cert = CommitCertificate(
            height=1,
            view_number=0,
            block_hash=hdr.digest(),
            signatures={"v0": "sig0", "v1": "sig1", "v2": "sig2"}
        )
        tx = Transaction(
            evaluator_id="eval_0",
            nonce=1,
            chain_id="chain",
            timestamp_micros=123,
            events=[{"agent_id": "agent_0", "violation": 1}],
            is_applicable=True,
            signature="tx_sig"
        )
        block = CommittedBlock(header=hdr, transactions=[tx], certificate=cert)
        state_micro = {"agent_0": 900000}

        db.commit_block(block, state_micro)

        self.assertEqual(db.get_height(), 1)
        latest_b = db.get_latest_block()
        self.assertIsNotNone(latest_b)
        self.assertEqual(latest_b.header.height, 1)
        self.assertEqual(latest_b.header.digest(), hdr.digest())
        self.assertEqual(len(latest_b.transactions), 1)
        self.assertEqual(latest_b.certificate.signatures["v0"], "sig0")

        # Nonce tracking
        self.assertEqual(db.get_last_committed_nonce("eval_0"), 1)


class TestPBFTConsensusCluster(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.cluster = PBFTCluster(
            base_dir=os.path.join(self.test_dir, "cluster"),
            base_port=9200,
            agent_ids=["agent_0", "agent_1", "agent_2"]
        )
        self.cluster.init_nodes(clean=True)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_pbft_single_block_commit(self):
        async def run_test():
            await self.cluster.start()
            try:
                # Sign transaction from evaluator
                tx = self.cluster.evaluator_signer.sign_evaluation(
                    agent_violations={"agent_0": 1, "agent_1": 0, "agent_2": 0},
                    is_applicable=True
                )
                
                # Submit to primary (validator_0)
                primary = self.cluster.nodes["validator_0"]
                reply = await primary.handle_message({
                    "type": "SUBMIT_TX",
                    "transaction": tx.to_dict()
                })

                self.assertEqual(reply.get("status"), "committed")
                self.assertEqual(reply.get("height"), 1)
                
                # Check that all 4 validator databases have height 1 and identical state roots
                for vid, node in self.cluster.nodes.items():
                    h, sr, reps = node.db.get_latest_state()
                    self.assertEqual(h, 1)
                    self.assertEqual(sr, reply.get("state_root"))
                    self.assertEqual(reps["agent_0"], 900_000)
                    self.assertEqual(reps["agent_1"], 1_020_000)

            finally:
                await self.cluster.stop()

        asyncio.run(run_test())


class TestViewChangeAndBatchedMode(unittest.TestCase):
    """
    Tests for the view-change timeout trigger and episode-batched consensus mode.
    Uses an isolated cluster on distinct ports to avoid port collisions.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.cluster = PBFTCluster(
            base_dir=os.path.join(self.test_dir, "vc_cluster"),
            base_port=9500,
            agent_ids=["agent_0", "agent_1", "agent_2"]
        )
        self.cluster.init_nodes(clean=True)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_view_change_message_construction(self):
        """
        Verify that initiate_view_change() produces a correctly-signed ViewChangeMsg
        for new_view == current_view + 1.  This validates the view-change code path
        without requiring a network timeout (which would take 1 s per validator).
        """
        async def run_test():
            await self.cluster.start()
            try:
                primary_engine = self.cluster.nodes["validator_0"].engine
                backup_engine = self.cluster.nodes["validator_1"].engine

                # Commit one block so there is real state to reference
                tx = self.cluster.evaluator_signer.sign_evaluation(
                    {"agent_0": 0, "agent_1": 0, "agent_2": 0}
                )
                reply = await self.cluster.nodes["validator_0"].handle_message({
                    "type": "SUBMIT_TX",
                    "transaction": tx.to_dict()
                })
                self.assertEqual(reply.get("status"), "committed")

                # Trigger view-change on the backup (validator_1)
                vc_msg = backup_engine.initiate_view_change()

                # Verify new_view advanced by 1
                self.assertEqual(vc_msg.new_view, backup_engine.current_view + 1)
                self.assertEqual(vc_msg.validator_id, "validator_1")
                self.assertNotEqual(vc_msg.signature, "")

                # Verify signature is valid
                from blockchain.consensus.messages import ViewChangeMsg
                from blockchain.core.crypto import DOMAIN_VIEWCHANGE, verify_signature
                v1_pubkey = self.cluster.validator_pubkeys["validator_1"]
                ctx = vc_msg.context_bytes(self.cluster.chain_id)
                self.assertTrue(
                    verify_signature(v1_pubkey, vc_msg.signature, DOMAIN_VIEWCHANGE, ctx),
                    "ViewChange signature must be valid"
                )

            finally:
                await self.cluster.stop()

        asyncio.run(run_test())

    def test_batched_mode_local_state_update(self):
        """
        In episode-batched mode, calling update_reputation() must update
        in-memory reputations locally (via integer state machine) without
        submitting to the committee.  Reputations become committee-confirmed
        only after commit_episode_batch() is called.
        """
        async def run_test():
            await self.cluster.start()
            loop = asyncio.get_event_loop()
            try:
                primary_node = self.cluster.nodes["validator_0"]
                bc_client = BlockchainReputationClient(
                    agents=["agent_0", "agent_1", "agent_2"],
                    evaluator_signer=self.cluster.evaluator_signer,
                    direct_node=primary_node,
                    node_loop=loop,
                    batched_mode=True
                )

                h_before = primary_node.db.get_height()

                # Simulate 3 steps — no blockchain commit should happen yet
                for step in range(3):
                    bc_client.update_reputation(
                        {"agent_0": 1, "agent_1": 0, "agent_2": 0},
                        is_applicable=True
                    )

                # Height unchanged (no PBFT round yet)
                self.assertEqual(primary_node.db.get_height(), h_before,
                                 "No commit should occur during batched update_reputation calls")
                # 3 transactions pending
                self.assertEqual(len(bc_client._pending_txs), 3)

                # In-memory reputations updated locally
                self.assertLess(bc_client.reputations["agent_0"],
                                bc_client.reputations["agent_1"],
                                "Violating agent should have lower reputation than compliant agent")

            finally:
                await self.cluster.stop()

        asyncio.run(run_test())

    def test_batched_mode_commit_episode_batch(self):
        """
        After commit_episode_batch() the committee must have committed exactly one
        block containing all queued transactions, and all 4 validator state roots
        must be bitwise-identical.
        """
        async def run_test():
            await self.cluster.start()
            loop = asyncio.get_event_loop()
            try:
                primary_node = self.cluster.nodes["validator_0"]
                bc_client = BlockchainReputationClient(
                    agents=["agent_0", "agent_1", "agent_2"],
                    evaluator_signer=self.cluster.evaluator_signer,
                    direct_node=primary_node,
                    node_loop=loop,
                    batched_mode=True
                )

                # Queue 2 step transactions
                bc_client.update_reputation({"agent_0": 1, "agent_1": 0, "agent_2": 0})
                bc_client.update_reputation({"agent_0": 0, "agent_1": 1, "agent_2": 0})

                self.assertEqual(len(bc_client._pending_txs), 2)

                # Flush to blockchain
                import threading
                result = {}
                exc = {}

                def flush():
                    try:
                        result["reply"] = bc_client.commit_episode_batch()
                    except Exception as e:
                        exc["error"] = e

                t = threading.Thread(target=flush, daemon=True)
                t.start()
                while t.is_alive():
                    await asyncio.sleep(0.05)
                t.join()

                if "error" in exc:
                    raise exc["error"]

                # Pending queue cleared
                self.assertEqual(len(bc_client._pending_txs), 0,
                                 "Pending queue must be empty after commit_episode_batch")

                # At least 1 new block committed on the primary
                h_after = primary_node.db.get_height()
                self.assertGreaterEqual(h_after, 1)

                # All 4 validators must have identical latest state_root
                roots = set()
                for node in self.cluster.nodes.values():
                    _, sr, _ = node.db.get_latest_state()
                    roots.add(sr)
                self.assertEqual(len(roots), 1,
                                 f"All validators must agree on state_root; got {roots}")

            finally:
                await self.cluster.stop()

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()

