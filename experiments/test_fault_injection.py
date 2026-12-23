"""
Fault-Injection Test Suite for GGRL Permissioned Blockchain.
Evaluates 5 critical Byzantine and network fault scenarios specified in Section 11:
- FIT-1: Forged Transaction (Invalid Ed25519 signature rejected)
- FIT-2: Replayed Transaction (Duplicate/stale nonce rejected)
- FIT-3: State-Root Mismatch (Tampered proposal rejected by honest backups)
- FIT-4: Validator Crash Liveness (1 node dead; 3 nodes maintain consensus)
- FIT-5: Crash-Recovery Catch-Up (Killed node restarts, replays blocks, matches state root)
"""

import asyncio
import os
import shutil
import tempfile
import time
import json
from typing import Dict, Any

from blockchain.cluster import PBFTCluster
from blockchain.core.models import Transaction, BlockHeader
from blockchain.core.crypto import DOMAIN_TX, DOMAIN_PREPREPARE, sign_message, generate_key_pair
from blockchain.consensus.messages import PrePrepareMsg


async def run_fit_1_forged_tx(cluster: PBFTCluster) -> Dict[str, Any]:
    """FIT-1: Evaluator transaction with forged signature rejected at mempool."""
    primary = cluster.nodes["validator_0"]
    h_before = primary.db.get_height()

    # Create transaction with forged/corrupted signature
    forged_tx = cluster.evaluator_signer.sign_evaluation(
        {"agent_0": 1, "agent_1": 0}, is_applicable=True
    )
    forged_tx.signature = "deadbeef" * 16  # Invalid 64-byte hex signature

    reply = await primary.handle_message({
        "type": "SUBMIT_TX",
        "transaction": forged_tx.to_dict()
    })

    h_after = primary.db.get_height()
    success = (reply.get("status") == "error" and "signature" in reply.get("reason", "").lower() and h_after == h_before)
    return {
        "test_id": "FIT-1",
        "name": "Forged Transaction",
        "passed": success,
        "detail": f"Status: {reply.get('status')}, Reason: {reply.get('reason')}, Blocks Committed: {h_after - h_before}"
    }


async def run_fit_2_replayed_nonce(cluster: PBFTCluster) -> Dict[str, Any]:
    """FIT-2: Resubmission of past nonce rejected by mempool."""
    primary = cluster.nodes["validator_0"]
    # Sync signer nonce to last committed nonce
    last_nonce = primary.db.get_last_committed_nonce(cluster.evaluator_signer.evaluator_id)
    cluster.evaluator_signer.set_nonce(last_nonce)

    # 1. Commit valid transaction
    valid_tx = cluster.evaluator_signer.sign_evaluation(
        {"agent_0": 1, "agent_1": 0}, is_applicable=True
    )
    res1 = await primary.handle_message({
        "type": "SUBMIT_TX",
        "transaction": valid_tx.to_dict()
    })
    assert res1.get("status") == "committed", f"Setup failed: {res1}"
    h_after_commit = primary.db.get_height()

    # 2. Re-submit the exact same transaction
    res2 = await primary.handle_message({
        "type": "SUBMIT_TX",
        "transaction": valid_tx.to_dict()
    })

    h_after_replay = primary.db.get_height()
    success = (res2.get("status") == "error" and "replayed" in res2.get("reason", "").lower() and h_after_replay == h_after_commit)
    return {
        "test_id": "FIT-2",
        "name": "Replayed Nonce",
        "passed": success,
        "detail": f"Status: {res2.get('status')}, Reason: {res2.get('reason')}, Additional Blocks: {h_after_replay - h_after_commit}"
    }


async def run_fit_3_state_root_mismatch(cluster: PBFTCluster) -> Dict[str, Any]:
    """FIT-3: Byzantine proposal with tampered state root rejected by honest backups."""
    backup1 = cluster.nodes["validator_1"]
    backup2 = cluster.nodes["validator_2"]

    # Valid transaction
    valid_tx = cluster.evaluator_signer.sign_evaluation(
        {"agent_0": 0, "agent_1": 0}, is_applicable=True
    )

    # Malicious primary creates proposal with fabricated state root
    seq = cluster.nodes["validator_0"].db.get_height() + 1
    fake_state_root = "ff" * 32
    hdr = BlockHeader(
        height=seq,
        prev_block_hash=cluster.nodes["validator_0"].db.get_latest_block().header.digest(),
        merkle_root="0" * 64,
        state_root=fake_state_root,
        view_number=0,
        proposer_id="validator_0",
        timestamp_micros=int(time.time() * 1_000_000)
    )

    pp_msg = PrePrepareMsg(
        view_number=0,
        sequence_number=seq,
        block_header=hdr,
        transactions=[valid_tx],
        proposer_id="validator_0"
    )
    pp_ctx = pp_msg.context_bytes(cluster.chain_id)
    pp_msg.signature = sign_message(cluster.validator_privkeys["validator_0"], DOMAIN_PREPREPARE, pp_ctx)

    # Honest backup processes pre-prepare
    p_vote1 = backup1.engine.handle_pre_prepare(pp_msg)
    p_vote2 = backup2.engine.handle_pre_prepare(pp_msg)

    # Both honest backups MUST reject and return None
    success = (p_vote1 is None and p_vote2 is None)
    return {
        "test_id": "FIT-3",
        "name": "State-Root Mismatch (Tampered Proposal)",
        "passed": success,
        "detail": f"Backup1 Vote: {p_vote1}, Backup2 Vote: {p_vote2} (Both None = Proposal Rejected)"
    }


async def run_fit_4_validator_crash(cluster: PBFTCluster) -> Dict[str, Any]:
    """FIT-4: Kill validator_3; remaining 3 nodes maintain consensus quorum."""
    # Crash validator_3
    await cluster.stop_node("validator_3")

    primary = cluster.nodes["validator_0"]
    # Sync nonce to last committed
    last_nonce = primary.db.get_last_committed_nonce(cluster.evaluator_signer.evaluator_id)
    cluster.evaluator_signer.set_nonce(last_nonce)

    h_before = primary.db.get_height()

    # Submit valid transaction to remaining 3 nodes
    tx = cluster.evaluator_signer.sign_evaluation(
        {"agent_0": 0, "agent_1": 1}, is_applicable=True
    )
    reply = await primary.handle_message({
        "type": "SUBMIT_TX",
        "transaction": tx.to_dict()
    })

    h_after = primary.db.get_height()
    success = (reply.get("status") == "committed" and h_after == h_before + 1)
    
    # Verify quorum signatures count >= 3
    cert = reply.get("certificate", {})
    sigs_count = len(cert.get("signatures", {}))
    success = success and (sigs_count >= 3) and ("validator_3" not in cert.get("signatures", {}))

    return {
        "test_id": "FIT-4",
        "name": "Validator Crash Liveness (f=1)",
        "passed": success,
        "detail": f"Committed: {reply.get('status')}, Height: {h_after}, Quorum Signatures: {sigs_count} (Excludes Dead Node)"
    }


async def run_fit_5_restart_recovery(cluster: PBFTCluster) -> Dict[str, Any]:
    """FIT-5: Commit additional blocks, restart validator_3, verify catch-up and bitwise state root."""
    primary = cluster.nodes["validator_0"]

    # Commit 2 more blocks while validator_3 is dead
    for _ in range(2):
        tx = cluster.evaluator_signer.sign_evaluation({"agent_0": 0}, is_applicable=True)
        res = await primary.handle_message({"type": "SUBMIT_TX", "transaction": tx.to_dict()})
        assert res.get("status") == "committed"

    h_primary = primary.db.get_height()
    primary_sr = primary.engine.current_state_root

    # Restart validator_3 and trigger catch-up synchronization
    await cluster.restart_node("validator_3")
    v3 = cluster.nodes["validator_3"]
    h_v3 = v3.db.get_height()
    v3_sr = v3.engine.current_state_root

    success = (h_v3 == h_primary and v3_sr == primary_sr)
    return {
        "test_id": "FIT-5",
        "name": "Crash-Recovery Catch-Up",
        "passed": success,
        "detail": f"Target Height: {h_primary}, V3 Height: {h_v3}, State Root Bitwise Match: {v3_sr == primary_sr}"
    }


async def main():
    test_dir = tempfile.mkdtemp()
    results_dir = os.path.abspath("results_blockchain")
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 70)
    print("GGRL PERMISSIONED BLOCKCHAIN FAULT-INJECTION SUITE (FIT-1 .. FIT-5)")
    print("=" * 70)

    cluster = PBFTCluster(
        base_dir=os.path.join(test_dir, "fit_cluster"),
        base_port=9300,
        agent_ids=[f"agent_{i}" for i in range(5)]
    )
    cluster.init_nodes(clean=True)
    await cluster.start()

    results = []
    try:
        r1 = await run_fit_1_forged_tx(cluster)
        print(f"[{'PASS' if r1['passed'] else 'FAIL'}] {r1['test_id']}: {r1['name']}")
        print(f"       {r1['detail']}")
        results.append(r1)

        r2 = await run_fit_2_replayed_nonce(cluster)
        print(f"[{'PASS' if r2['passed'] else 'FAIL'}] {r2['test_id']}: {r2['name']}")
        print(f"       {r2['detail']}")
        results.append(r2)

        r3 = await run_fit_3_state_root_mismatch(cluster)
        print(f"[{'PASS' if r3['passed'] else 'FAIL'}] {r3['test_id']}: {r3['name']}")
        print(f"       {r3['detail']}")
        results.append(r3)

        r4 = await run_fit_4_validator_crash(cluster)
        print(f"[{'PASS' if r4['passed'] else 'FAIL'}] {r4['test_id']}: {r4['name']}")
        print(f"       {r4['detail']}")
        results.append(r4)

        r5 = await run_fit_5_restart_recovery(cluster)
        print(f"[{'PASS' if r5['passed'] else 'FAIL'}] {r5['test_id']}: {r5['name']}")
        print(f"       {r5['detail']}")
        results.append(r5)

    finally:
        await cluster.stop()
        shutil.rmtree(test_dir)

    out_json = os.path.join(results_dir, "fault_injection_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    print("=" * 70)
    all_pass = all(r["passed"] for r in results)
    print(f"Fault-Injection Summary: {sum(r['passed'] for r in results)}/5 Passed. Saved to {out_json}")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
