"""
Persistent SQLite Storage in WAL Mode for GGRL Permissioned Blockchain.
Provides atomic block commits, state snapshots, and evaluator nonce tracking.
"""

import sqlite3
import json
import os
from typing import Dict, Any, Optional, Tuple, List
from blockchain.core.models import BlockHeader, CommitCertificate, CommittedBlock, Transaction
from blockchain.core.serialization import canonical_json


class LedgerDatabase:
    """
    SQLite ledger storage for a single validator node.
    Enforces WAL journal mode and atomic transactions.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_schema()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        return conn

    def _init_schema(self) -> None:
        conn = self._get_connection()
        with conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS blocks (
                    height INTEGER PRIMARY KEY,
                    block_hash TEXT NOT NULL UNIQUE,
                    prev_hash TEXT NOT NULL,
                    merkle_root TEXT NOT NULL,
                    state_root TEXT NOT NULL,
                    view_number INTEGER NOT NULL,
                    proposer_id TEXT NOT NULL,
                    timestamp_micros INTEGER NOT NULL,
                    transactions_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS certificates (
                    height INTEGER PRIMARY KEY,
                    block_hash TEXT NOT NULL,
                    view_number INTEGER NOT NULL,
                    signatures_json TEXT NOT NULL,
                    FOREIGN KEY(height) REFERENCES blocks(height)
                );

                CREATE TABLE IF NOT EXISTS state_roots (
                    height INTEGER PRIMARY KEY,
                    state_root TEXT NOT NULL,
                    reputations_micro_json TEXT NOT NULL,
                    FOREIGN KEY(height) REFERENCES blocks(height)
                );

                CREATE TABLE IF NOT EXISTS evaluator_nonces (
                    evaluator_id TEXT PRIMARY KEY,
                    last_committed_nonce INTEGER NOT NULL
                );
            """)
        conn.close()

    def init_genesis(
        self,
        genesis_block: CommittedBlock,
        initial_state_micro: Dict[str, int]
    ) -> None:
        """Initialize database with genesis block if empty."""
        conn = self._get_connection()
        with conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM blocks;")
            if cur.fetchone()[0] == 0:
                self._insert_block_atomic(cur, genesis_block, initial_state_micro)
        conn.close()

    def commit_block(
        self,
        block: CommittedBlock,
        state_micro: Dict[str, int]
    ) -> None:
        """Atomically commit a block, its certificate, state root, and updated nonces."""
        conn = self._get_connection()
        with conn:
            cur = conn.cursor()
            self._insert_block_atomic(cur, block, state_micro)
        conn.close()

    def _insert_block_atomic(
        self,
        cur: sqlite3.Cursor,
        block: CommittedBlock,
        state_micro: Dict[str, int]
    ) -> None:
        hdr = block.header
        txs_json = json.dumps([t.to_dict() for t in block.transactions])
        sigs_json = json.dumps(block.certificate.signatures)
        rep_json = json.dumps(state_micro)

        cur.execute(
            """
            INSERT INTO blocks (
                height, block_hash, prev_hash, merkle_root, state_root,
                view_number, proposer_id, timestamp_micros, transactions_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                hdr.height,
                hdr.digest(),
                hdr.prev_block_hash,
                hdr.merkle_root,
                hdr.state_root,
                hdr.view_number,
                hdr.proposer_id,
                hdr.timestamp_micros,
                txs_json
            )
        )

        cur.execute(
            """
            INSERT INTO certificates (height, block_hash, view_number, signatures_json)
            VALUES (?, ?, ?, ?);
            """,
            (hdr.height, hdr.digest(), block.certificate.view_number, sigs_json)
        )

        cur.execute(
            """
            INSERT INTO state_roots (height, state_root, reputations_micro_json)
            VALUES (?, ?, ?);
            """,
            (hdr.height, hdr.state_root, rep_json)
        )

        # Update evaluator nonces
        for tx in block.transactions:
            cur.execute(
                """
                INSERT INTO evaluator_nonces (evaluator_id, last_committed_nonce)
                VALUES (?, ?)
                ON CONFLICT(evaluator_id) DO UPDATE SET
                    last_committed_nonce = MAX(last_committed_nonce, excluded.last_committed_nonce);
                """,
                (tx.evaluator_id, tx.nonce)
            )

    def get_latest_block(self) -> Optional[CommittedBlock]:
        """Fetch the committed block with highest height."""
        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT b.height, b.block_hash, b.prev_hash, b.merkle_root, b.state_root,
                   b.view_number, b.proposer_id, b.timestamp_micros, b.transactions_json,
                   c.signatures_json, c.view_number
            FROM blocks b
            JOIN certificates c ON b.height = c.height
            ORDER BY b.height DESC LIMIT 1;
        """)
        row = cur.fetchone()
        conn.close()
        if not row:
            return None
        return self._row_to_committed_block(row)

    def get_block(self, height: int) -> Optional[CommittedBlock]:
        """Fetch committed block at specific height."""
        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT b.height, b.block_hash, b.prev_hash, b.merkle_root, b.state_root,
                   b.view_number, b.proposer_id, b.timestamp_micros, b.transactions_json,
                   c.signatures_json, c.view_number
            FROM blocks b
            JOIN certificates c ON b.height = c.height
            WHERE b.height = ?;
        """, (height,))
        row = cur.fetchone()
        conn.close()
        if not row:
            return None
        return self._row_to_committed_block(row)

    def _row_to_committed_block(self, row: Tuple) -> CommittedBlock:
        height, bh, prev_h, m_root, s_root, view_num, proposer, ts, txs_json, sigs_json, cert_view = row
        hdr = BlockHeader(
            height=height,
            prev_block_hash=prev_h,
            merkle_root=m_root,
            state_root=s_root,
            view_number=view_num,
            proposer_id=proposer,
            timestamp_micros=ts
        )
        txs_dicts = json.loads(txs_json)
        transactions = [Transaction.from_dict(d) for d in txs_dicts]
        sigs = json.loads(sigs_json)
        cert = CommitCertificate(
            height=height,
            view_number=cert_view,
            block_hash=bh,
            signatures=sigs
        )
        return CommittedBlock(header=hdr, transactions=transactions, certificate=cert)

    def get_latest_state(self) -> Tuple[int, str, Dict[str, int]]:
        """Return (height, state_root, reputations_micro) for latest committed state."""
        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT height, state_root, reputations_micro_json
            FROM state_roots
            ORDER BY height DESC LIMIT 1;
        """)
        row = cur.fetchone()
        conn.close()
        if not row:
            return (0, "", {})
        return (row[0], row[1], json.loads(row[2]))

    def get_last_committed_nonce(self, evaluator_id: str) -> int:
        """Return last committed nonce for given evaluator (0 if none committed)."""
        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute("SELECT last_committed_nonce FROM evaluator_nonces WHERE evaluator_id = ?;", (evaluator_id,))
        row = cur.fetchone()
        conn.close()
        if not row:
            return 0
        return int(row[0])

    def get_height(self) -> int:
        """Return current highest committed block height."""
        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute("SELECT COALESCE(MAX(height), -1) FROM blocks;")
        h = cur.fetchone()[0]
        conn.close()
        return int(h)

    def get_blocks_range(self, start_height: int, end_height: int) -> List[CommittedBlock]:
        """Fetch contiguous range of committed blocks [start_height, end_height]."""
        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT b.height, b.block_hash, b.prev_hash, b.merkle_root, b.state_root,
                   b.view_number, b.proposer_id, b.timestamp_micros, b.transactions_json,
                   c.signatures_json, c.view_number
            FROM blocks b
            JOIN certificates c ON b.height = c.height
            WHERE b.height >= ? AND b.height <= ?
            ORDER BY b.height ASC;
        """, (start_height, end_height))
        rows = cur.fetchall()
        conn.close()
        return [self._row_to_committed_block(r) for r in rows]

