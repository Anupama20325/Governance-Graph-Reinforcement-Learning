"""
Four-Validator PBFT Committee Cluster Manager for GGRL.
Manages 4 validator node instances, their SQLite databases, cryptographic keys,
and networking loopback for benchmarking and fault-injection testing.
"""

import asyncio
import os
import shutil
import time
from typing import Dict, List, Tuple, Optional
from cryptography.hazmat.primitives.asymmetric import ed25519

from blockchain.core.crypto import generate_key_pair, public_key_to_hex
from blockchain.consensus.node import ValidatorNode
from blockchain.client.evaluator_signer import EvaluatorSigner


class PBFTCluster:
    """
    Manages a 4-validator PBFT committee on loopback localhost.
    """

    def __init__(
        self,
        base_dir: str = "results_blockchain/cluster",
        base_port: int = 9100,
        agent_ids: Optional[List[str]] = None,
        chain_id: str = "ggrl-permissioned-v1"
    ):
        self.base_dir = os.path.abspath(base_dir)
        self.base_port = base_port
        self.agent_ids = agent_ids or [f"agent_{i}" for i in range(5)]
        self.chain_id = chain_id

        # Generate keys for 4 validators
        self.validator_privkeys: Dict[str, ed25519.Ed25519PrivateKey] = {}
        self.validator_pubkeys: Dict[str, str] = {}
        self.peer_addresses: Dict[str, Tuple[str, int]] = {}

        for i in range(4):
            vid = f"validator_{i}"
            priv, pub_hex = generate_key_pair()
            self.validator_privkeys[vid] = priv
            self.validator_pubkeys[vid] = pub_hex
            self.peer_addresses[vid] = ("127.0.0.1", base_port + i)

        # Evaluator identity
        eval_priv, eval_pub = generate_key_pair()
        self.evaluator_signer = EvaluatorSigner("evaluator_0", eval_priv, chain_id=chain_id)
        self.evaluator_pubkeys = {"evaluator_0": eval_pub}

        self.nodes: Dict[str, ValidatorNode] = {}
        self._server_tasks: Dict[str, asyncio.Task] = {}

    def init_nodes(self, clean: bool = True) -> None:
        """Initialize database directories and instantiate ValidatorNodes."""
        if clean and os.path.exists(self.base_dir):
            shutil.rmtree(self.base_dir)

        os.makedirs(self.base_dir, exist_ok=True)

        for i in range(4):
            vid = f"validator_{i}"
            db_dir = os.path.join(self.base_dir, vid)
            os.makedirs(db_dir, exist_ok=True)
            db_path = os.path.join(db_dir, "ledger.db")

            node = ValidatorNode(
                validator_id=vid,
                host="127.0.0.1",
                port=self.base_port + i,
                peer_addresses=self.peer_addresses,
                private_key=self.validator_privkeys[vid],
                validator_pubkeys=self.validator_pubkeys,
                evaluator_pubkeys=self.evaluator_pubkeys,
                db_path=db_path,
                agent_ids=self.agent_ids,
                chain_id=self.chain_id
            )
            self.nodes[vid] = node

    async def start(self) -> None:
        """Start all 4 validator servers concurrently."""
        for vid, node in self.nodes.items():
            await node.start()

    async def stop(self) -> None:
        """Stop all validator servers."""
        for vid, node in self.nodes.items():
            await node.stop()

    async def stop_node(self, vid: str) -> None:
        """Simulate crash of single validator (FIT-4)."""
        if vid in self.nodes:
            await self.nodes[vid].stop()

    async def restart_node(self, vid: str) -> None:
        """Simulate restart of recovered validator (FIT-5)."""
        if vid in self.nodes:
            idx = int(vid.split("_")[1])
            db_path = os.path.join(self.base_dir, vid, "ledger.db")
            # Recreate node to reload from disk
            new_node = ValidatorNode(
                validator_id=vid,
                host="127.0.0.1",
                port=self.base_port + idx,
                peer_addresses=self.peer_addresses,
                private_key=self.validator_privkeys[vid],
                validator_pubkeys=self.validator_pubkeys,
                evaluator_pubkeys=self.evaluator_pubkeys,
                db_path=db_path,
                agent_ids=self.agent_ids,
                chain_id=self.chain_id
            )
            self.nodes[vid] = new_node
            await new_node.start()
            await new_node.trigger_sync()

    def get_primary_endpoint(self) -> Tuple[str, int]:
        return self.peer_addresses["validator_0"]

