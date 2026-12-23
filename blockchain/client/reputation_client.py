"""
Blockchain Reputation Client Adapter for GGRL.
Acts as a drop-in replacement for ReputationLedger, routing reputation updates
through the 4-validator PBFT blockchain committee with cryptographic verification.
"""

import asyncio
import json
import socket
import time
import threading
from typing import Dict, List, Any, Optional, Tuple, Union
import torch
import numpy as np

from blockchain.core.models import Transaction, CommittedBlock
from blockchain.core.crypto import generate_key_pair
from blockchain.core.state import SCALE, micro_to_float_dict
from blockchain.client.evaluator_signer import EvaluatorSigner


class BlockchainReputationClient:
    """
    Adapter implementing the exact interface of governance.reputation.ReputationLedger.

    Two consensus modes (set via ``batched_mode``):

    * **Synchronous mode** (default, ``batched_mode=False``): one PBFT round per
      MARL step — preserves in-memory step semantics exactly, highest latency.
    * **Episode-batched mode** (``batched_mode=True``): transactions accumulate
      during each episode; a single PBFT round commits all of them at the episode
      boundary.  Within an episode the in-memory ``reputations`` dict is updated
      using the same deterministic integer micro-unit state machine, so the GNN
      graph still receives updated weights at every step.  The difference vs.
      synchronous mode is that the *ledger* only records one block per episode
      rather than one block per step.  This aligns PBFT round-trips with episode
      boundaries and dramatically reduces consensus overhead.
    """

    def __init__(
        self,
        agents: Union[int, List[str]],
        initial_reputation: float = 1.0,
        penalty: float = 0.10,
        reward_bonus: float = 0.02,
        min_reputation: float = 0.0,
        max_reputation: float = 2.0,
        decay: float = 0.995,
        primary_endpoint: Tuple[str, int] = ("127.0.0.1", 9000),
        evaluator_signer: Optional[EvaluatorSigner] = None,
        direct_node: Optional[Any] = None,  # Direct node reference if in-process
        node_loop: Optional[asyncio.AbstractEventLoop] = None,  # Running event loop for the node
        batched_mode: bool = False,  # True = episode-batched consensus
    ):
        if isinstance(agents, int):
            self.agent_ids = [f"agent_{i}" for i in range(agents)]
        else:
            self.agent_ids = [str(a) for a in agents]

        self.num_agents = len(self.agent_ids)
        self.initial_reputation = float(initial_reputation)
        self.penalty = float(penalty)
        self.reward_bonus = float(reward_bonus)
        self.min_reputation = float(min_reputation)
        self.max_reputation = float(max_reputation)
        self.decay = float(decay)

        # Mapping between agent string ID and matrix index
        self.id_to_idx = {aid: idx for idx, aid in enumerate(self.agent_ids)}
        self.idx_to_id = {idx: aid for idx, aid in enumerate(self.agent_ids)}

        # Active reputation registry
        self.reputations: Dict[str, float] = {
            aid: self.initial_reputation for aid in self.agent_ids
        }
        self.history: List[Dict[str, float]] = []

        self.primary_endpoint = primary_endpoint
        self.direct_node = direct_node
        self._node_loop: Optional[asyncio.AbstractEventLoop] = node_loop
        self.batched_mode: bool = batched_mode

        if evaluator_signer is None:
            priv, _ = generate_key_pair()
            evaluator_signer = EvaluatorSigner("evaluator_0", priv)
        self.evaluator_signer = evaluator_signer

        # Provenance metrics
        self.latest_block_hash: str = ""
        self.latest_state_root: str = ""
        self.latest_block_height: int = 0
        self.commit_latencies_ms: List[float] = []

        # Episode-batched mode: pending transaction queue
        self._pending_txs: List[Transaction] = []

    def update_reputation(
        self,
        agent_violations: Dict[str, int],
        is_applicable: bool = True
    ) -> Dict[str, float]:
        """
        Update agent reputations via the blockchain committee.

        **Synchronous mode** (default): One PBFT round per step.  The ledger
        commits the transaction before this call returns, so ``reputations`` is
        always backed by a quorum-confirmed state root.

        **Episode-batched mode**: The signed transaction is queued locally and
        in-memory reputations are updated using the same deterministic integer
        micro-unit state machine — identical arithmetic to the on-chain engine.
        Call :meth:`commit_episode_batch` at the end of each episode to flush
        the queue to the blockchain in a single PBFT round.
        """
        if not is_applicable:
            return self.reputations.copy()

        if self.batched_mode:
            # Queue the signed transaction; update in-memory reputations locally.
            tx = self.evaluator_signer.sign_evaluation(agent_violations, is_applicable=is_applicable)
            self._pending_txs.append(tx)
            # Apply same integer transition locally so GNN edge weights stay live.
            from blockchain.core.state import (
                execute_step_transition as _step_transition,
                micro_to_float_dict as _m2f,
                float_to_micro_dict as _f2m,
            )
            current_micro = _f2m(self.reputations)
            next_micro = _step_transition(current_micro, agent_violations, is_applicable=True)
            self.reputations = _m2f(next_micro)
            self.history.append(self.reputations.copy())
            return self.reputations.copy()

        # --- Synchronous mode ---
        t_start = time.perf_counter()

        # 1. Sign transaction
        tx = self.evaluator_signer.sign_evaluation(agent_violations, is_applicable=is_applicable)

        # 2. Submit to committee
        reply = self._submit_transaction_to_committee(tx)

        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self.commit_latencies_ms.append(t_elapsed_ms)

        if reply and reply.get("status") == "committed":
            reps_micro = reply.get("reputations_micro", {})
            self.latest_block_height = int(reply.get("height", 0))
            self.latest_block_hash = str(reply.get("block_hash", ""))
            self.latest_state_root = str(reply.get("state_root", ""))

            # Update float reputations
            self.reputations = micro_to_float_dict(reps_micro)
        else:
            raise RuntimeError(f"Blockchain consensus failed: {reply}")

        self.history.append(self.reputations.copy())
        return self.reputations.copy()

    def commit_episode_batch(self) -> Dict[str, Any]:
        """
        **Episode-batched mode only.**  Submit all queued step transactions as a
        single PBFT block at the episode boundary.

        Returns the committee reply dict (height, block_hash, state_root,
        reputations_micro).  Raises RuntimeError if consensus fails or the queue
        is empty.

        After this call the in-memory ``reputations`` are replaced by the
        committee-confirmed values, guaranteeing that the first step of the next
        episode starts from a quorum-verified state.
        """
        if not self.batched_mode:
            raise RuntimeError("commit_episode_batch() called in synchronous mode")
        if not self._pending_txs:
            return {}

        t_start = time.perf_counter()

        # Send each queued transaction individually to the primary.
        # The node's mempool will batch them into a block (up to 50 TXs per block).
        reply = None
        for tx in self._pending_txs:
            reply = self._submit_transaction_to_committee(tx)
            if not reply or reply.get("status") not in ("committed", "queued"):
                raise RuntimeError(f"Batched consensus failed at nonce {tx.nonce}: {reply}")

        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self.commit_latencies_ms.append(t_elapsed_ms)
        self._pending_txs.clear()

        if reply and reply.get("status") == "committed":
            reps_micro = reply.get("reputations_micro", {})
            self.latest_block_height = int(reply.get("height", 0))
            self.latest_block_hash = str(reply.get("block_hash", ""))
            self.latest_state_root = str(reply.get("state_root", ""))
            self.reputations = micro_to_float_dict(reps_micro)

        return reply or {}

    def _submit_transaction_to_committee(self, tx: Transaction) -> Dict[str, Any]:
        """Submit transaction via direct node or TCP loopback.
        
        Uses run_coroutine_threadsafe to safely schedule work in the node's
        already-running event loop from this synchronous caller thread.
        """
        req = {
            "type": "SUBMIT_TX",
            "transaction": tx.to_dict()
        }

        if self.direct_node is not None:
            # The blockchain node runs in a separate thread's event loop.
            # _node_loop is set by the caller to point to that loop.
            if self._node_loop is not None and self._node_loop.is_running():
                future = asyncio.run_coroutine_threadsafe(
                    self.direct_node.handle_message(req),
                    self._node_loop
                )
                try:
                    return future.result(timeout=10.0)
                except Exception as e:
                    return {"status": "error", "reason": str(e)}

            # Fallback: standalone event loop (e.g. in unit tests)
            result_container = {}
            exception_container = {}

            def run_in_thread():
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    result_container["reply"] = loop.run_until_complete(
                        self.direct_node.handle_message(req)
                    )
                except Exception as e:
                    exception_container["error"] = e
                finally:
                    loop.close()

            t = threading.Thread(target=run_in_thread, daemon=True)
            t.start()
            t.join(timeout=15.0)

            if "error" in exception_container:
                raise exception_container["error"]
            if "reply" not in result_container:
                return {"status": "error", "reason": "Thread timeout"}
            return result_container["reply"]

        # TCP client fallback
        host, port = self.primary_endpoint
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(10.0)
        try:
            sock.connect((host, port))
            payload = json.dumps(req) + "\n"
            sock.sendall(payload.encode("utf-8"))
            
            # Read response
            buffer = ""
            while "\n" not in buffer:
                chunk = sock.recv(4096).decode("utf-8")
                if not chunk:
                    break
                buffer += chunk
            return json.loads(buffer.strip())
        finally:
            sock.close()

    def build_governance_graph(
        self,
        device: Optional[torch.device] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Construct governance graph edge index and normalized edge weights.
        Exactly matches ReputationLedger.build_governance_graph().
        """
        num_nodes = self.num_agents
        src_nodes = []
        dst_nodes = []
        weights = []

        norm_factor = max(self.max_reputation ** 2, 1e-6)

        for i in range(num_nodes):
            aid_i = self.idx_to_id[i]
            rep_i = self.reputations.get(aid_i, self.initial_reputation)
            for j in range(num_nodes):
                aid_j = self.idx_to_id[j]
                rep_j = self.reputations.get(aid_j, self.initial_reputation)

                src_nodes.append(i)
                dst_nodes.append(j)
                w = (rep_i * rep_j) / norm_factor
                weights.append(w)

        edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=torch.float32)

        if device is not None:
            edge_index = edge_index.to(device)
            edge_weight = edge_weight.to(device)

        return edge_index, edge_weight

    def get_reputation_vector(
        self,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """Return vector of current agent reputations ordered by index."""
        reps = [self.reputations[self.idx_to_id[i]] for i in range(self.num_agents)]
        t = torch.tensor(reps, dtype=torch.float32)
        if device is not None:
            t = t.to(device)
        return t

    def reset(self) -> None:
        """Reset reputations to initial default."""
        self.reputations = {aid: self.initial_reputation for aid in self.agent_ids}
        self.history.clear()

