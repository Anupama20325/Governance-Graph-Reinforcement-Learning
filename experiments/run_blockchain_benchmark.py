"""
Controlled Empirical Benchmark: GGRL with 4-Validator PBFT Blockchain Governance.
Measures commit latency, throughput, storage footprint, and RL training overhead.
Validates state-root consensus bitwise identity across all 4 validator databases.
Stores all outputs strictly under results_blockchain/.
"""

import os
import sys
import time
import json
import shutil
import asyncio
import threading
from typing import List, Tuple
import numpy as np
import pandas as pd
import torch

# Ensure repository root is on sys.path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from environments.env_factory import make_env, get_env_spaces, extract_agent_positions
from governance.evaluator import GovernanceEvaluator
from governance.metrics import calculate_episode_metrics
from algorithms.ggrl import GGRL
from blockchain.cluster import PBFTCluster
from blockchain.client.reputation_client import BlockchainReputationClient
from blockchain.storage.database import LedgerDatabase


def measure_directory_size_bytes(dir_path: str) -> int:
    """Compute total bytes occupied by files in a directory."""
    total_bytes = 0
    for root, _, files in os.walk(dir_path):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.exists(fp):
                total_bytes += os.path.getsize(fp)
    return total_bytes


def run_training_experiment(
    use_blockchain: bool,
    episodes: int = 10,
    seed: int = 101,
    cluster: PBFTCluster = None,
    node_loop=None,          # asyncio.AbstractEventLoop running the PBFT nodes
    batched_mode: bool = False
) -> Tuple[float, pd.DataFrame, List[float]]:
    """
    Run bounded MARL training loop for GGRL on Spread environment.
    If use_blockchain=True, substitutes ReputationLedger with BlockchainReputationClient.
    Returns (elapsed_seconds, results_df, commit_latencies_ms).
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = make_env("Spread", num_agents=5, max_cycles=25, seed=seed)
    spaces = get_env_spaces(env)
    agent_obs_dims = {aid: spaces[aid]["obs_dim"] for aid in env.possible_agents}
    agent_act_dims = {aid: spaces[aid]["act_dim"] for aid in env.possible_agents}
    agent_ids = sorted(list(env.possible_agents))

    evaluator = GovernanceEvaluator(env_name="Spread", collision_threshold=0.30)
    algo = GGRL(agent_obs_dims, agent_act_dims)

    bc_client = None
    if use_blockchain and cluster:
        primary_node = cluster.nodes["validator_0"]
        bc_client = BlockchainReputationClient(
            agents=agent_ids,
            evaluator_signer=cluster.evaluator_signer,
            direct_node=primary_node,
            node_loop=node_loop,
            batched_mode=batched_mode
        )
        # Drop-in adapter substitution preserving exact interface
        algo.reputation_ledger = bc_client

    records = []
    t_start = time.perf_counter()

    for ep in range(episodes):
        obs_dict, infos = env.reset(seed=seed + ep)
        agent_raw_returns = {aid: 0.0 for aid in agent_ids}
        step_entropies = []

        for step in range(25):
            positions = extract_agent_positions(env)
            if not positions:
                positions = {aid: np.zeros(2, dtype=np.float32) for aid in agent_ids}

            actions, lps, vals, ent = algo.act(obs_dict, positions)
            step_entropies.append(ent)

            next_obs_dict, rewards_dict, terminations, truncations, infos = env.step(actions)
            step_positions = extract_agent_positions(env)
            if not step_positions:
                step_positions = positions

            eval_res = evaluator.evaluate_step(actions, positions=step_positions, env=env)

            for aid, r in rewards_dict.items():
                agent_raw_returns[aid] += float(r)

            done = any(terminations.values()) or any(truncations.values()) or (step == 24)
            costs = {aid: float(eval_res.agent_violations.get(aid, 0)) for aid in agent_ids}

            aug_rewards = algo.compute_step_augmented_rewards(
                raw_rewards=rewards_dict,
                agent_violations=eval_res.agent_violations,
                policy_entropies={aid: ent for aid in agent_ids},
                is_applicable=eval_res.is_applicable
            )
            # Synchronous reputation update
            # Synchronous reputation update
            algo.update_reputation(eval_res.agent_violations, is_applicable=eval_res.is_applicable)

            algo.buffer.insert(
                obs_dict=obs_dict,
                positions=positions,
                actions=actions,
                log_probs=lps,
                raw_rewards=rewards_dict,
                aug_rewards=aug_rewards,
                values=vals,
                done=done,
                costs=costs,
                cost_values=np.zeros(len(agent_ids), dtype=np.float32)
            )

            obs_dict = next_obs_dict
            if done:
                break

        algo.update()
        eval_summary = evaluator.reset_episode()

        # Episode-batched mode: flush queue to blockchain at episode boundary
        if bc_client and bc_client.batched_mode:
            import threading as _threading
            _result = {}
            def _flush():
                _result["r"] = bc_client.commit_episode_batch()
            _t = _threading.Thread(target=_flush, daemon=True)
            _t.start()
            _t.join(timeout=15.0)

        metrics = calculate_episode_metrics(
            agent_raw_returns=agent_raw_returns,
            evaluator_summary=eval_summary,
            policy_entropies=step_entropies
        )

        record = {
            "Episode": ep + 1,
            "Environment": "Spread",
            "Algorithm": ("GGRL_BLOCKCHAIN_BATCHED" if (bc_client and bc_client.batched_mode)
                          else "GGRL_BLOCKCHAIN" if use_blockchain
                          else "GGRL_IN_MEMORY"),
            "Seed": seed,
            "Raw_Return_Total": round(metrics["raw_return_total"], 3),
            "Raw_Return_Mean": round(metrics["raw_return_mean"], 3),
            "Jains_Fairness": round(metrics["jains_fairness"], 4),
            "Collision_Events": metrics.get("collision_events", 0),
            "Compliance_Rate": metrics.get("compliance_rate", "N/A")
        }
        records.append(record)

    t_elapsed = time.perf_counter() - t_start
    env.close()

    latencies = bc_client.commit_latencies_ms if bc_client else []
    return t_elapsed, pd.DataFrame(records), latencies


async def run_benchmark():
    out_dir = os.path.abspath("results_blockchain")
    os.makedirs(out_dir, exist_ok=True)
    cluster_dir = os.path.join(out_dir, "pbft_committee")

    episodes = 10
    seed = 101

    print("=" * 75)
    print("GGRL BLOCKCHAIN GOVERNANCE EMPIRICAL BENCHMARK (10 Episodes, Spread, N=5)")
    print("=" * 75)

    # 1. Baseline: Standard GGRL (in-memory ReputationLedger)
    print("\n[1/3] Running Baseline GGRL (In-Memory ReputationLedger)...")
    t_baseline, df_baseline, _ = run_training_experiment(
        use_blockchain=False, episodes=episodes, seed=seed
    )
    baseline_csv = os.path.join(out_dir, "baseline_ggrl_results.csv")
    df_baseline.to_csv(baseline_csv, index=False)
    print(f"      Baseline Completed in {t_baseline:.2f}s | Saved to {baseline_csv}")

    # 2. Blockchain GGRL: 4-Validator PBFT Committee
    print("\n[2/3] Initializing 4-Validator PBFT Committee...")
    cluster = PBFTCluster(
        base_dir=cluster_dir,
        base_port=9400,
        agent_ids=[f"agent_{i}" for i in range(5)]
    )
    cluster.init_nodes(clean=True)
    await cluster.start()

    # Get the currently running event loop so we can pass it to the
    # synchronous training thread via run_coroutine_threadsafe
    node_loop = asyncio.get_event_loop()

    bc_result_ref = {}

    def bc_training_thread():
        bc_result_ref["result"] = run_training_experiment(
            use_blockchain=True, episodes=episodes, seed=seed,
            cluster=cluster, node_loop=node_loop
        )

    try:
        print("      Running GGRL with PBFT Blockchain Adapter (synchronous)...")
        bc_thread = threading.Thread(target=bc_training_thread, daemon=True)
        bc_thread.start()
        # Yield control back to the event loop repeatedly while thread is live
        while bc_thread.is_alive():
            await asyncio.sleep(0.05)
        bc_thread.join()

        t_bc, df_bc, latencies = bc_result_ref["result"]
        bc_csv = os.path.join(out_dir, "blockchain_ggrl_results.csv")
        df_bc.to_csv(bc_csv, index=False)
        print(f"      Blockchain GGRL (sync) Completed in {t_bc:.2f}s | Saved to {bc_csv}")

    finally:
        await cluster.stop()

    # 2b. Episode-Batched Blockchain GGRL
    print("\n[2b] Episode-Batched PBFT Mode (1 block per episode)...")
    cluster_dir_batched = os.path.join(out_dir, "pbft_committee_batched")
    cluster_batched = PBFTCluster(
        base_dir=cluster_dir_batched,
        base_port=9450,
        agent_ids=[f"agent_{i}" for i in range(5)]
    )
    cluster_batched.init_nodes(clean=True)
    await cluster_batched.start()
    node_loop_batched = asyncio.get_event_loop()

    batch_result_ref = {}

    def bc_batched_thread():
        batch_result_ref["result"] = run_training_experiment(
            use_blockchain=True, episodes=episodes, seed=seed,
            cluster=cluster_batched, node_loop=node_loop_batched,
            batched_mode=True
        )

    try:
        bt = threading.Thread(target=bc_batched_thread, daemon=True)
        bt.start()
        while bt.is_alive():
            await asyncio.sleep(0.05)
        bt.join()

        t_bc_b, df_bc_b, latencies_b = batch_result_ref["result"]
        bc_b_csv = os.path.join(out_dir, "blockchain_ggrl_batched_results.csv")
        df_bc_b.to_csv(bc_b_csv, index=False)
        print(f"      Blockchain GGRL (batched) Completed in {t_bc_b:.2f}s | Saved to {bc_b_csv}")

    finally:
        await cluster_batched.stop()

    # 3. Ledger Auditing & Bitwise Consistency Verification
    print("\n[3/3] Auditing Validator Databases and Consensus Integrity...")
    audit_start = time.perf_counter()
    
    val_heights = {}
    val_state_roots = {}
    val_block_hashes = {}
    val_reputations = {}
    val_disk_bytes = {}

    for i in range(4):
        vid = f"validator_{i}"
        db_path = os.path.join(cluster_dir, vid, "ledger.db")
        db = LedgerDatabase(db_path)

        h = db.get_height()
        latest_b = db.get_latest_block()
        _, s_root, reps = db.get_latest_state()
        d_bytes = measure_directory_size_bytes(os.path.join(cluster_dir, vid))

        val_heights[vid] = h
        val_block_hashes[vid] = latest_b.header.digest() if latest_b else ""
        val_state_roots[vid] = s_root
        val_reputations[vid] = reps
        val_disk_bytes[vid] = d_bytes

    # Independent cryptographic chain verification across all blocks
    v0_db = LedgerDatabase(os.path.join(cluster_dir, "validator_0", "ledger.db"))
    total_blocks = v0_db.get_height() + 1
    blocks = v0_db.get_blocks_range(0, total_blocks - 1)
    
    chain_valid = True
    for idx in range(1, len(blocks)):
        prev_b = blocks[idx - 1]
        curr_b = blocks[idx]
        if curr_b.header.prev_block_hash != prev_b.header.digest():
            chain_valid = False
            break

    audit_time_ms = (time.perf_counter() - audit_start) * 1000.0

    # 4. Metric Syntheses
    total_disk_kb = sum(val_disk_bytes.values()) / 1024.0
    total_txs = sum(len(b.transactions) for b in blocks)
    total_consensus_time_s = sum(latencies) / 1000.0 if latencies else 1e-6
    tps = total_txs / total_consensus_time_s if total_consensus_time_s > 0 else 0.0

    overhead_pct = ((t_bc - t_baseline) / max(t_baseline, 1e-6)) * 100.0

    # State identity check
    all_heights_match = len(set(val_heights.values())) == 1
    all_hashes_match = len(set(val_block_hashes.values())) == 1
    all_roots_match = len(set(val_state_roots.values())) == 1
    all_reps_match = all(r == val_reputations["validator_0"] for r in val_reputations.values())

    metrics_summary = {
        "episodes": episodes,
        "synchronous_mode": {
            "total_committed_blocks": total_blocks,
            "total_transactions": total_txs,
            "baseline_runtime_seconds": round(t_baseline, 3),
            "blockchain_runtime_seconds": round(t_bc, 3),
            "training_slowdown_percent": round(overhead_pct, 2),
            "commit_latency_ms": {
                "mean": round(float(np.mean(latencies)), 2) if latencies else 0,
                "median": round(float(np.median(latencies)), 2) if latencies else 0,
                "min": round(float(np.min(latencies)), 2) if latencies else 0,
                "max": round(float(np.max(latencies)), 2) if latencies else 0,
                "p95": round(float(np.percentile(latencies, 95)), 2) if latencies else 0
            },
            "throughput_tps": round(tps, 2),
            "storage_footprint_kb": {
                "total_all_validators_kb": round(total_disk_kb, 2),
                "per_validator_mean_kb": round(total_disk_kb / 4.0, 2)
            },
            "audit_verification_time_ms": round(audit_time_ms, 2),
            "cryptographic_chain_valid": chain_valid,
            "consensus_consistency": {
                "all_heights_match": all_heights_match,
                "all_block_hashes_match": all_hashes_match,
                "all_state_roots_match": all_roots_match,
                "all_reputations_match": all_reps_match,
                "height": val_heights["validator_0"],
                "state_root": val_state_roots["validator_0"],
                "block_hash": val_block_hashes["validator_0"],
                "reputations_micro": val_reputations["validator_0"]
            }
        },
        "batched_mode": {
            "episodes": episodes,
            "runtime_seconds": round(t_bc_b, 3),
            "training_slowdown_percent": round(((t_bc_b - t_baseline) / max(t_baseline, 1e-6)) * 100.0, 2),
            "episode_commit_latency_ms": {
                "mean": round(float(np.mean(latencies_b)), 2) if latencies_b else 0,
                "median": round(float(np.median(latencies_b)), 2) if latencies_b else 0,
                "p95": round(float(np.percentile(latencies_b, 95)), 2) if latencies_b else 0
            },
            "blocks_per_episode": f"~{episodes} (1 per episode)",
            "note": "In-memory reps updated per-step; blockchain commit once per episode boundary"
        }
    }

    summary_file = os.path.join(out_dir, "blockchain_benchmark_summary.json")
    with open(summary_file, "w") as f:
        json.dump(metrics_summary, f, indent=2)

    print("\n" + "=" * 75)
    print("EMPIRICAL BENCHMARK RESULTS SUMMARY (IEEE Access Safe Metrics)")
    print("=" * 75)
    print(f"Total Committed Blocks (sync): {total_blocks} (1 Genesis + {total_blocks - 1})")
    print(f"Total Transactions (sync):     {total_txs}")
    print(f"Baseline Training Runtime:     {t_baseline:.2f} s")
    print(f"Blockchain Runtime (sync):     {t_bc:.2f} s  | Overhead: {overhead_pct:.2f} %")
    print(f"Blockchain Runtime (batched):  {t_bc_b:.2f} s  | Overhead: {((t_bc_b - t_baseline)/max(t_baseline,1e-6)*100):.2f} %")
    if latencies:
        print(f"Sync Commit Latency Mean/p95:  {np.mean(latencies):.2f} / {np.percentile(latencies, 95):.2f} ms")
    if latencies_b:
        print(f"Batched Commit Latency Mean:   {np.mean(latencies_b):.2f} ms (1 commit/episode)")
    print(f"Throughput (sync):             {tps:.2f} TPS")
    print(f"Storage Growth (4 nodes):      {total_disk_kb:.2f} KB ({total_disk_kb / 4.0:.2f} KB/node)")
    print(f"Audit Verification Time:       {audit_time_ms:.2f} ms (Chain Valid: {chain_valid})")
    print(f"Bitwise State Root Match:      {all_roots_match} ({val_state_roots['validator_0'][:16]}...)")
    print(f"Bitwise Reputation Match:      {all_reps_match}")
    print(f"Summary JSON Written:          {summary_file}")
    print("=" * 75)


if __name__ == "__main__":
    asyncio.run(run_benchmark())

