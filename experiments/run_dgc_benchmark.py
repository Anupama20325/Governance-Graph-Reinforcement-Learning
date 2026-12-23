"""
Parallel Benchmark Runner for DGC-GGRL Redesign (Stage 3 Sanity & Stage 4 Batches 4A/4B).

Usage:
  Sanity (7 core models, seed 42, 2,500 steps):
    PYTHONPATH=. python3 experiments/run_dgc_benchmark.py --mode sanity --workers 4 \
      --output_dir results_redesign_v2/sanity

  Batch 4A (35 core runs: 7 models x 5 seeds, 250k steps):
    PYTHONPATH=. python3 experiments/run_dgc_benchmark.py --mode batch4a --workers 6 \
      --output_dir results_redesign_v2/screen_250k

  Batch 4B (10 controller-ablation runs: DGC-GGRL-Fixed + DualAscent x 5 seeds, 250k steps):
    PYTHONPATH=. python3 experiments/run_dgc_benchmark.py --mode batch4b --workers 6 \
      --output_dir results_redesign_v2/screen_250k
"""

import argparse
import csv
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List

import torch

from experiments.dgc_trainer import (
    ALL_SUPPORTED_ALGOS,
    BATCH_4A_ALGOS,
    BATCH_4B_ALGOS,
    DEFAULT_TEST_SEEDS,
    DEFAULT_VAL_SEEDS,
    train_and_evaluate,
)


def _worker(job: Dict[str, Any]) -> Dict[str, Any]:
    return train_and_evaluate(
        algo_name=job["algo"],
        seed=job["seed"],
        total_timesteps=job["timesteps"],
        output_dir=job["output_dir"],
        eval_interval=job["eval_interval"],
        val_seeds=job["val_seeds"],
        test_seeds=job["test_seeds"],
        target_budget=job["target_budget"],
    )


def _git_short_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _aggregate_summaries(output_dir: str) -> None:
    rows: List[Dict[str, Any]] = []
    for fname in sorted(os.listdir(output_dir)):
        if fname.endswith("_summary.json"):
            with open(os.path.join(output_dir, fname)) as f:
                data = json.load(f)
            rows.append(data["final_test"])
            rows.append(data["best_test"])
    if not rows:
        return
    out_csv = os.path.join(output_dir, "test_results_summary.csv")
    fields = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sanity", "batch4a", "batch4b", "all"], required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--target_budget", type=float, default=0.03)
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == "sanity":
        algos = BATCH_4A_ALGOS
        seeds = [42] if args.seeds is None else args.seeds
        timesteps = 2500 if args.timesteps is None else args.timesteps
        eval_interval = 1250 if args.eval_interval is None else args.eval_interval
        test_seeds = list(range(9101, 9121))  # 20 fast deterministic test ep for sanity
    elif args.mode == "batch4a":
        algos = BATCH_4A_ALGOS
        seeds = [42, 123, 2026, 7, 21] if args.seeds is None else args.seeds
        timesteps = 250000 if args.timesteps is None else args.timesteps
        eval_interval = 25000 if args.eval_interval is None else args.eval_interval
        test_seeds = DEFAULT_TEST_SEEDS  # 100 episodes/seed
    elif args.mode == "batch4b":
        algos = BATCH_4B_ALGOS
        seeds = [42, 123, 2026, 7, 21] if args.seeds is None else args.seeds
        timesteps = 250000 if args.timesteps is None else args.timesteps
        eval_interval = 25000 if args.eval_interval is None else args.eval_interval
        test_seeds = DEFAULT_TEST_SEEDS
    else:
        algos = ALL_SUPPORTED_ALGOS
        seeds = [42, 123, 2026, 7, 21] if args.seeds is None else args.seeds
        timesteps = 250000 if args.timesteps is None else args.timesteps
        eval_interval = 25000 if args.eval_interval is None else args.eval_interval
        test_seeds = DEFAULT_TEST_SEEDS

    cfg = {
        "mode": args.mode,
        "git_commit": _git_short_hash(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch_version": torch.__version__,
        "cpu_count": os.cpu_count(),
        "algos": algos,
        "seeds": seeds,
        "timesteps": timesteps,
        "eval_interval": eval_interval,
        "val_seeds": DEFAULT_VAL_SEEDS,
        "n_test_seeds": len(test_seeds),
        "test_seed_range": [test_seeds[0], test_seeds[-1]],
        "target_budget": args.target_budget,
        "lambda_0": 0.0,
        "kp": 0.5,
        "ki": 0.05,
        "kd": 0.1,
        "alpha_d": 0.2,
        "rho_i": 1.0,
        "lambda_max": 20.0,
    }
    cfg_path = os.path.join(args.output_dir, f"run_config_{args.mode}.json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)

    jobs: List[Dict[str, Any]] = []
    for algo in algos:
        for seed in seeds:
            summary_path = os.path.join(args.output_dir, f"{algo}_seed{seed}_summary.json")
            if args.skip_existing and os.path.exists(summary_path):
                print(f"[SKIP] {algo} seed={seed} (summary exists)", flush=True)
                continue
            jobs.append({
                "algo": algo,
                "seed": seed,
                "timesteps": timesteps,
                "output_dir": args.output_dir,
                "eval_interval": eval_interval,
                "val_seeds": DEFAULT_VAL_SEEDS,
                "test_seeds": test_seeds,
                "target_budget": args.target_budget,
            })

    print(f"[START] mode={args.mode} jobs={len(jobs)} workers={args.workers} ts={timesteps}", flush=True)
    t0 = time.time()
    failures: List[str] = []

    if jobs:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
            fut_map = {ex.submit(_worker, j): j for j in jobs}
            for fut in as_completed(fut_map):
                j = fut_map[fut]
                try:
                    fut.result()
                except Exception as exc:
                    msg = f"{j['algo']} seed={j['seed']}: {exc}"
                    failures.append(msg)
                    print(f"[FAIL] {msg}", flush=True)

    _aggregate_summaries(args.output_dir)
    elapsed = time.time() - t0
    print(f"[FINISH] mode={args.mode} wall={elapsed:.1f}s failures={len(failures)}", flush=True)
    if failures:
        for m in failures:
            print("  FAILURE:", m, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
