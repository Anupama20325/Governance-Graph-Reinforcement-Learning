"""
Controlled Training-Budget Pilot (Task 7).

Evaluates remediated MAPPO and GGRL on GovernanceSpreadEnv at:
- 100,000 environment timesteps
- 250,000 environment timesteps
- 500,000 environment timesteps

Uses matched training seeds, disjoint validation seeds (VAL_SEEDS), and
disjoint held-out deterministic test seeds (TEST_SEEDS).
Plots:
- Training return
- Evaluation return
- Governance compliance
- Policy entropy
- Value loss
- Actor loss
"""

import os
import json
import time
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.remediated_trainer import train_and_evaluate

OUT_DIR = "results_phase1_remediation/training_budget"
SEEDS = [42, 123, 2026]
ALGOS = ["MAPPO", "GGRL"]
TOTAL_TIMESTEPS = 500000
EVAL_INTERVAL = 25000
MILESTONES = [100000, 250000, 500000]


def _run_worker(algo_name: str, seed: int, total_timesteps: int):
    train_df, eval_df, summary = train_and_evaluate(
        algo_name=algo_name,
        seed=seed,
        total_timesteps=total_timesteps,
        output_dir=OUT_DIR,
        eval_interval_timesteps=EVAL_INTERVAL,
        checkpoint_milestones=MILESTONES,
        lambda_penalty=1.0,
    )
    train_df.to_csv(os.path.join(OUT_DIR, f"{algo_name}_seed{seed}_train.csv"), index=False)
    eval_df.to_csv(os.path.join(OUT_DIR, f"{algo_name}_seed{seed}_eval.csv"), index=False)
    return algo_name, seed, summary


def plot_budget_curves(out_dir: str):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=300)
    colors = {"MAPPO": "#2b5c8f", "GGRL": "#7570b3"}

    train_dfs = []
    eval_dfs = []
    for algo in ALGOS:
        for seed in SEEDS:
            tf = os.path.join(out_dir, f"{algo}_seed{seed}_train.csv")
            ef = os.path.join(out_dir, f"{algo}_seed{seed}_eval.csv")
            if os.path.exists(tf):
                train_dfs.append(pd.read_csv(tf))
            if os.path.exists(ef):
                eval_dfs.append(pd.read_csv(ef))

    if not train_dfs or not eval_dfs:
        print("No training/eval CSVs found to plot.")
        return

    all_train = pd.concat(train_dfs, ignore_index=True)
    all_eval = pd.concat(eval_dfs, ignore_index=True)

    # Bin training curves every 10,000 timesteps for clean visualization
    all_train["TS_Bin"] = ((all_train["Timesteps"] - 1) // 10000 + 1) * 10000

    # 1. Training Return (Raw)
    ax = axes[0, 0]
    for algo in ALGOS:
        sub = all_train[all_train["Algorithm"] == algo]
        grp = sub.groupby("TS_Bin")["Train_Raw_Return"]
        m, s = grp.mean(), grp.std().fillna(0.0)
        ax.plot(m.index / 1000.0, m.values, label=algo, color=colors[algo], lw=1.8)
        ax.fill_between(m.index / 1000.0, m.values - s.values, m.values + s.values, color=colors[algo], alpha=0.18)
    ax.set_title("(a) Training Raw Return")
    ax.set_xlabel("Timesteps (x1000)")
    ax.set_ylabel("Raw Return")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend()

    # 2. Evaluation Return (Deterministic Val)
    ax = axes[0, 1]
    for algo in ALGOS:
        sub = all_eval[all_eval["Algorithm"] == algo]
        grp = sub.groupby("Timesteps")["eval_raw_return"]
        m, s = grp.mean(), grp.std().fillna(0.0)
        ax.plot(m.index / 1000.0, m.values, marker="o", ms=3.5, label=algo, color=colors[algo], lw=1.8)
        ax.fill_between(m.index / 1000.0, m.values - s.values, m.values + s.values, color=colors[algo], alpha=0.18)
    ax.set_title("(b) Validation Deterministic Raw Return")
    ax.set_xlabel("Timesteps (x1000)")
    ax.set_ylabel("Eval Raw Return")
    ax.grid(True, linestyle=":", alpha=0.5)

    # 3. Governance Compliance (Deterministic Val)
    ax = axes[0, 2]
    for algo in ALGOS:
        sub = all_eval[all_eval["Algorithm"] == algo]
        grp = sub.groupby("Timesteps")["eval_compliance_pct"]
        m, s = grp.mean(), grp.std().fillna(0.0)
        ax.plot(m.index / 1000.0, m.values, marker="o", ms=3.5, label=algo, color=colors[algo], lw=1.8)
        ax.fill_between(m.index / 1000.0, m.values - s.values, m.values + s.values, color=colors[algo], alpha=0.18)
    ax.set_title("(c) Validation Governance Compliance (%)")
    ax.set_xlabel("Timesteps (x1000)")
    ax.set_ylabel("Compliance (%)")
    ax.grid(True, linestyle=":", alpha=0.5)

    # 4. Policy Entropy
    ax = axes[1, 0]
    for algo in ALGOS:
        sub = all_train[all_train["Algorithm"] == algo]
        grp = sub.groupby("TS_Bin")["Train_Entropy"]
        m = grp.mean()
        ax.plot(m.index / 1000.0, m.values, label=algo, color=colors[algo], lw=1.6)
    ax.set_title("(d) Policy Entropy")
    ax.set_xlabel("Timesteps (x1000)")
    ax.set_ylabel("Shannon Entropy")
    ax.grid(True, linestyle=":", alpha=0.5)

    # 5. Value Loss (Critic Loss)
    ax = axes[1, 1]
    for algo in ALGOS:
        sub = all_train[all_train["Algorithm"] == algo]
        grp = sub.groupby("TS_Bin")["Critic_Loss"]
        m = grp.mean()
        ax.plot(m.index / 1000.0, m.values, label=algo, color=colors[algo], lw=1.6)
    ax.set_title("(e) Critic (Value) Loss")
    ax.set_xlabel("Timesteps (x1000)")
    ax.set_ylabel("MSE Loss")
    ax.grid(True, linestyle=":", alpha=0.5)

    # 6. Actor Loss
    ax = axes[1, 2]
    for algo in ALGOS:
        sub = all_train[all_train["Algorithm"] == algo]
        grp = sub.groupby("TS_Bin")["Actor_Loss"]
        m = grp.mean()
        ax.plot(m.index / 1000.0, m.values, label=algo, color=colors[algo], lw=1.6)
    ax.set_title("(f) Actor Policy Loss")
    ax.set_xlabel("Timesteps (x1000)")
    ax.set_ylabel("PPO Surrogate Loss")
    ax.grid(True, linestyle=":", alpha=0.5)

    for ax in axes.flat:
        for ms in [100, 250, 500]:
            ax.axvline(ms, color="#555555", linestyle="--", lw=0.8, alpha=0.6)

    fig.suptitle("Training-Budget Pilot (100k, 250k, 500k Timesteps): Remediated MAPPO vs. GGRL", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_budget_curves.png"), dpi=300)
    plt.savefig(os.path.join(out_dir, "training_budget_curves.pdf"))
    plt.close()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.time()
    jobs = [(algo, seed, args.timesteps) for algo in ALGOS for seed in SEEDS]
    test_rows = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_run_worker, a, s, ts): (a, s) for a, s, ts in jobs}
        for fut in as_completed(futures):
            algo_name, seed, summ = fut.result()
            print(f"[DONE] {algo_name} seed={seed} in {summ['elapsed_seconds']:.1f}s")
            for ms in summ["milestones"]:
                test_rows.append(ms)
            test_rows.append(summ["final_test"])
            test_rows.append(summ["best_val_test"])

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(os.path.join(OUT_DIR, "training_budget_test_results.csv"), index=False)
    plot_budget_curves(OUT_DIR)
    print(f"All training-budget pilot runs completed in {(time.time()-t0)/60:.2f} min.")


if __name__ == "__main__":
    main()
