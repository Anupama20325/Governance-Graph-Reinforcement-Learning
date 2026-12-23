"""
Validator Node Network Process for GGRL Permissioned Blockchain.
Runs an asynchronous TCP server listening for PBFT consensus messages and client transactions.
"""

import asyncio
import json
import logging
import os
import time
from typing import Dict, List, Optional, Any, Tuple
from cryptography.hazmat.primitives.asymmetric import ed25519

from blockchain.core.models import Transaction, CommittedBlock
from blockchain.storage.database import LedgerDatabase
from blockchain.consensus.engine import PBFTEngine
from blockchain.consensus.mempool import Mempool
from blockchain.consensus.messages import (
    PrePrepareMsg, PrepareMsg, CommitMsg, ViewChangeMsg, SyncRequestMsg, SyncResponseMsg
)

logger = logging.getLogger("ValidatorNode")


class ValidatorNode:
    """
    An independent PBFT validator node running an asyncio TCP server.
    """

    def __init__(
        self,
        validator_id: str,
        host: str,
        port: int,
        peer_addresses: Dict[str, Tuple[str, int]],  # vid -> (host, port)
        private_key: ed25519.Ed25519PrivateKey,
        validator_pubkeys: Dict[str, str],
        evaluator_pubkeys: Dict[str, str],
        db_path: str,
        agent_ids: List[str],
        chain_id: str = "ggrl-permissioned-v1"
    ):
        self.validator_id = validator_id
        self.host = host
        self.port = port
        self.peer_addresses = peer_addresses
        self.private_key = private_key
        self.validator_pubkeys = validator_pubkeys
        self.evaluator_pubkeys = evaluator_pubkeys
        self.db_path = db_path
        self.agent_ids = agent_ids
        self.chain_id = chain_id

        self.db = LedgerDatabase(db_path)
        self.engine = PBFTEngine(
            validator_id=validator_id,
            private_key=private_key,
            validator_pubkeys=validator_pubkeys,
            evaluator_pubkeys=evaluator_pubkeys,
            db=self.db,
            agent_ids=agent_ids,
            chain_id=chain_id
        )
        self.mempool = Mempool(evaluator_pubkeys)

        self.server: Optional[asyncio.AbstractServer] = None
        self._running = False
        
        # Pending client futures: sequence_number -> asyncio.Future
        self._client_reply_futures: Dict[int, asyncio.Future] = {}

    async def start(self) -> None:
        """Start the node TCP server."""
        self._running = True
        self.server = await asyncio.start_server(
            self._handle_client_connection,
            self.host,
            self.port
        )
        logger.info("Validator %s listening on %s:%d", self.validator_id, self.host, self.port)

    async def stop(self) -> None:
        """Gracefully stop node."""
        self._running = False
        if self.server:
            self.server.close()
            await self.server.wait_closed()
        logger.info("Validator %s stopped", self.validator_id)

    async def _send_to_peer(self, peer_id: str, payload_dict: Dict[str, Any]) -> bool:
        if peer_id not in self.peer_addresses:
            return False
        host, port = self.peer_addresses[peer_id]
        try:
            reader, writer = await asyncio.open_connection(host, port)
            data = json.dumps(payload_dict) + "\n"
            writer.write(data.encode("utf-8"))
            await writer.drain()
            writer.close()
            await writer.wait_closed()
            return True
        except Exception:
            return False

    async def broadcast(self, payload_dict: Dict[str, Any], include_self: bool = True) -> None:
        """Broadcast message to all committee peers."""
        tasks = []
        for vid in self.validator_pubkeys:
            if vid == self.validator_id:
                if include_self:
                    tasks.append(self.handle_message(payload_dict))
            else:
                tasks.append(self._send_to_peer(vid, payload_dict))
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _handle_client_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter
    ) -> None:
        """Handle incoming TCP connection from peer or evaluator client."""
        try:
            while self._running:
                line = await reader.readline()
                if not line:
                    break
                try:
                    msg_dict = json.loads(line.decode("utf-8").strip())
                    response = await self.handle_message(msg_dict)
                    if response is not None and not writer.is_closing():
                        resp_data = json.dumps(response) + "\n"
                        writer.write(resp_data.encode("utf-8"))
                        await writer.drain()
                except Exception as e:
                    logger.error("Error processing message on %s: %s", self.validator_id, e)
        except (ConnectionResetError, asyncio.IncompleteReadError, BrokenPipeError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Dispatcher for all incoming message types."""
        mtype = msg.get("type")

        if mtype == "SUBMIT_TX":
            return await self._handle_submit_tx(msg)

        elif mtype == "PREPREPARE":
            pp_msg = PrePrepareMsg.from_dict(msg)
            p_msg = self.engine.handle_pre_prepare(pp_msg)
            if p_msg:
                # Multicast Prepare vote
                asyncio.create_task(self.broadcast(p_msg.to_dict(), include_self=True))
            return {"status": "ok"}

        elif mtype == "PREPARE":
            p_msg = PrepareMsg.from_dict(msg)
            c_msg = self.engine.handle_prepare(p_msg)
            if c_msg:
                # Multicast Commit vote
                asyncio.create_task(self.broadcast(c_msg.to_dict(), include_self=True))
            return {"status": "ok"}

        elif mtype == "COMMIT":
            c_msg = CommitMsg.from_dict(msg)
            committed_block = self.engine.handle_commit(c_msg)
            if committed_block:
                seq = committed_block.header.height
                # Notify any pending client waiting on this sequence commit
                if seq in self._client_reply_futures:
                    fut = self._client_reply_futures.pop(seq)
                    if not fut.done():
                        fut.set_result(committed_block)
            return {"status": "ok"}

        elif mtype == "SYNC_REQUEST":
            from_h = int(msg.get("from_height", 0))
            blocks = self.db.get_blocks_range(from_h, self.engine.last_committed_height)
            return SyncResponseMsg(
                blocks=[b.to_dict() for b in blocks],
                validator_id=self.validator_id
            ).to_dict()

        elif mtype == "GET_STATE":
            h, sr, reps = self.db.get_latest_state()
            return {
                "height": h,
                "state_root": sr,
                "reputations_micro": reps
            }

        return None

    async def _handle_submit_tx(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        """Handle transaction submission from Evaluator Client."""
        tx = Transaction.from_dict(msg["transaction"])
        last_nonce = self.db.get_last_committed_nonce(tx.evaluator_id)

        admitted, reason = self.mempool.admit_transaction(tx, last_nonce)
        if not admitted:
            return {"status": "error", "reason": reason}

        # If we are primary, propose a new block
        if self.engine.is_primary():
            batch = self.mempool.get_batch(max_batch_size=50)
            if batch:
                proposal = self.engine.create_proposal(batch)
                if proposal:
                    pp_msg, p_msg = proposal
                    seq = pp_msg.sequence_number
                    
                    # Create future for commit
                    loop = asyncio.get_event_loop()
                    commit_future = loop.create_future()
                    self._client_reply_futures[seq] = commit_future

                    # Multicast PrePrepare to peers
                    await self.broadcast(pp_msg.to_dict(), include_self=False)
                    # Multicast Primary's own Prepare vote
                    await self.broadcast(p_msg.to_dict(), include_self=True)

                    # Await commit completion (timeout 5s)
                    try:
                        committed_block: CommittedBlock = await asyncio.wait_for(commit_future, timeout=5.0)
                        return {
                            "status": "committed",
                            "height": committed_block.header.height,
                            "block_hash": committed_block.header.digest(),
                            "state_root": committed_block.header.state_root,
                            "reputations_micro": self.engine.current_state_micro,
                            "certificate": committed_block.certificate.to_dict()
                        }
                    except asyncio.TimeoutError:
                        return {"status": "error", "reason": "Consensus timeout"}

        return {"status": "queued"}

    async def trigger_sync(self) -> int:
        """Query peers for missing blocks and catch up."""
        my_h = self.engine.last_committed_height
        for vid, (host, port) in self.peer_addresses.items():
            if vid == self.validator_id:
                continue
            try:
                reader, writer = await asyncio.open_connection(host, port)
                req = SyncRequestMsg(from_height=my_h + 1, validator_id=self.validator_id).to_dict()
                writer.write((json.dumps(req) + "\n").encode("utf-8"))
                await writer.drain()

                line = await reader.readline()
                writer.close()
                await writer.wait_closed()

                if line:
                    resp = json.loads(line.decode("utf-8"))
                    blocks = [CommittedBlock.from_dict(b) for b in resp.get("blocks", [])]
                    committed_count = self.engine.sync_from_blocks(blocks)
                    if committed_count > 0:
                        return committed_count
            except Exception:
                continue
        return 0
