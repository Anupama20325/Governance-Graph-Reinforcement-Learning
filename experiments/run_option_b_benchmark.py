"""
Option B Consolidated 6-Model Benchmark Runner.

Supports:
- Stage 2 sanity run: --sanity (2,500 timesteps = 100 eps, seed 42, all 6 models -> results_option_b/sanity/)
- Stage 3 full run:   --timesteps 250000 --seeds 42 123 2026 7 21 --workers 6 -> results_option_b/full_250k/
- Optional resumption via checkpoint state dicts.

IMPORTANT:
- All 6 models train under the IDENTICAL common reward objective:
    R_train,i = R_env,i - lambda_v * violation_i   (delta_rep=0.0, beta_entropy=0.0)
- `Full-GGRL` uses LocalEd25519AuditLogger (local Ed25519 + SHA-256 hash chain,
  explicitly NOT four-validator PBFT consensus).
- Actual 4-validator PBFT consensus overhead is benchmarked separately via
  `experiments/run_blockchain_benchmark.py`.
"""

import argparse
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List

import pandas as pd
import torch

from experiments.remediated_trainer import (
    SUPPORTED_ALGOS,
    TEST_SEEDS,
    VAL_SEEDS,
    train_and_evaluate,
)


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return "unknown"


def _run_worker(
    algo_name: str,
    seed: int,
    total_timesteps: int,
    output_dir: str,
    eval_interval: int,
    milestones: List[int],
    lambda_penalty: float,
    resume: bool,
) -> Dict[str, Any]:
    resume_path = None
    if resume:
        cand = os.path.join(output_dir, "checkpoints", f"{algo_name}_seed{seed}_final.pt")
        if os.path.exists(cand):
            resume_path = cand

    train_df, eval_df, summary = train_and_evaluate(
        algo_name=algo_name,
        seed=seed,
        total_timesteps=total_timesteps,
        output_dir=output_dir,
        eval_interval_timesteps=eval_interval,
        checkpoint_milestones=milestones,
        lambda_penalty=lambda_penalty,
        use_common_reward=True,
        val_seeds=VAL_SEEDS,
        test_seeds=TEST_SEEDS,
        resume_from=resume_path,
    )
    train_df.to_csv(os.path.join(output_dir, f"{algo_name}_seed{seed}_train.csv"), index=False)
    eval_df.to_csv(os.path.join(output_dir, f"{algo_name}_seed{seed}_eval.csv"), index=False)
    return {"algo": algo_name, "seed": seed, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description="Option B 6-Model Remediated Benchmark Runner")
    parser.add_argument("--sanity", action="store_true", help="Run 2,500-step (100-ep) sanity test on seed 42")
    parser.add_argument("--timesteps", type=int, default=250000)
    parser.add_argument("--eval_interval", type=int, default=25000)
    parser.add_argument("--milestones", type=int, nargs="*", default=[100000, 150000, 200000, 250000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 21])
    parser.add_argument("--algos", type=str, nargs="+", default=SUPPORTED_ALGOS)
    parser.add_argument("--lambda_penalty", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    if args.sanity:
        args.timesteps = 2500
        args.eval_interval = 1250
        args.milestones = [1250, 2500]
        args.seeds = [42]
        args.output_dir = args.output_dir or "results_option_b/sanity"
    else:
        args.output_dir = args.output_dir or f"results_option_b/full_{args.timesteps // 1000}k"

    os.makedirs(args.output_dir, exist_ok=True)
    meta = {
        "git_commit": _get_git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "sanity_mode": bool(args.sanity),
        "timesteps": args.timesteps,
        "eval_interval": args.eval_interval,
        "milestones": args.milestones,
        "seeds": args.seeds,
        "val_seeds": VAL_SEEDS,
        "test_seeds": TEST_SEEDS,
        "algos": args.algos,
        "lambda_penalty": args.lambda_penalty,
        "common_reward_objective": "R_train = R_env - lambda_penalty * violation (delta_rep=0, beta_entropy=0)",
        "full_ggrl_audit_mode": "local_ed25519_hash_chain_NOT_pbft",
    }
    with open(os.path.join(args.output_dir, "run_config.json"), "w") as f:
        json.dump(meta, f, indent=2)

    t0 = time.time()
    jobs = [(a, s) for a in args.algos for s in args.seeds]
    test_rows: List[Dict[str, Any]] = []
    per_seed_rows: List[Dict[str, Any]] = []
    audit_summaries: Dict[str, Any] = {}

    if args.workers <= 1 or len(jobs) == 1:
        results = [
            _run_worker(a, s, args.timesteps, args.output_dir, args.eval_interval, args.milestones, args.lambda_penalty, args.resume)
            for a, s in jobs
        ]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
            futs = [
                ex.submit(_run_worker, a, s, args.timesteps, args.output_dir, args.eval_interval, args.milestones, args.lambda_penalty, args.resume)
                for a, s in jobs
            ]
            for fut in as_completed(futs):
                res = fut.result()
                print(f"[DONE] {res['algo']:18s} seed={res['seed']} elapsed={res['summary']['elapsed_seconds']:.2f}s tx={res['summary']['blockchain_tx_count']}")
                results.append(res)

    for res in results:
        summ = res["summary"]
        for ms in summ["milestones"]:
            test_rows.append(ms)
        test_rows.append(summ["final_test"])
        test_rows.append(summ["best_val_test"])
        per_seed_rows.extend(summ["per_seed_test_rows"])
        audit_summaries[f"{res['algo']}_seed{res['seed']}"] = {
            "elapsed_seconds": summ["elapsed_seconds"],
            "blockchain_tx_count": summ["blockchain_tx_count"],
            "blockchain_commit_ms": summ["blockchain_commit_ms"],
            "audit_summary": summ["audit_summary"],
        }

    pd.DataFrame(test_rows).to_csv(os.path.join(args.output_dir, "test_results_summary.csv"), index=False)
    pd.DataFrame(per_seed_rows).to_csv(os.path.join(args.output_dir, "test_results_per_seed.csv"), index=False)
    with open(os.path.join(args.output_dir, "audit_summaries.json"), "w") as f:
        json.dump(audit_summaries, f, indent=2)

    print(f"Completed {len(jobs)} runs in {time.time() - t0:.2f}s -> {args.output_dir}")


if __name__ == "__main__":
    main()
