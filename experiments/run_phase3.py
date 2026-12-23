"""
Phase 3: Controlled Comparative Evaluation Runner.

Trains and evaluates 4 algorithms (MAPPO, GNN-MARL, ConstrainedRL, GGRL) across 5 matched seeds
on Simple Spread (100 episodes/seed, 2,000 episodes total).

Outputs:
- Per-episode CSVs in results_phase3/
- Per-seed summary CSV: results_phase3/seed_summaries.csv
- Aggregate statistical summary: results_phase3/aggregate_results.csv
- Comparative plots in results_phase3/plots/
- Complete checkpoints in results_phase3/checkpoints/
"""

import os
import sys
import argparse
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from experiments.run_experiment import run_experiment


SEEDS = [42, 123, 2026, 7, 21]
ALGORITHMS = ["mappo", "gnn_marl", "constrained_rl", "ggrl"]
ENV_NAME = "Spread"
EPISODES = 100
NUM_AGENTS = 5
MAX_CYCLES = 25


def run_phase3_suite(output_dir="results_phase3"):
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    print("=================================================================")
    print("STARTING PHASE 3: CONTROLLED COMPARATIVE EVALUATION")
    print(f"Algorithms: {ALGORITHMS}")
    print(f"Seeds: {SEEDS} (Total 5 seeds)")
    print(f"Episodes per run: {EPISODES} (Total 2,000 episodes)")
    print(f"Environment: {ENV_NAME} (N={NUM_AGENTS}, T={MAX_CYCLES})")
    print(f"Output Directory: {output_dir}")
    print("=================================================================\n")

    seed_summaries = []
    run_dfs = {}

    start_suite_time = time.time()

    for algo in ALGORITHMS:
        run_dfs[algo] = {}
        for seed in SEEDS:
            csv_path = os.path.join(output_dir, f"{ENV_NAME}_{algo.upper()}_seed{seed}_results.csv")
            
            # Check if run already completed
            if os.path.exists(csv_path):
                try:
                    df = pd.read_csv(csv_path)
                    if len(df) >= EPISODES:
                        print(f"Skipping already completed run: {algo.upper()} seed {seed} ({len(df)} episodes)")
                        run_dfs[algo][seed] = df
                        seed_summaries.append(summarize_seed(df, algo, seed))
                        continue
                except Exception:
                    pass

            print(f"\n--- Running {algo.upper()} | Seed {seed} ---")
            t0 = time.time()
            df = run_experiment(
                algo_name=algo,
                env_name=ENV_NAME,
                episodes=EPISODES,
                num_agents=NUM_AGENTS,
                max_cycles=MAX_CYCLES,
                seed=seed,
                output_dir=output_dir
            )
            elapsed = time.time() - t0
            print(f"Finished {algo.upper()} seed {seed} in {elapsed:.1f}s")
            run_dfs[algo][seed] = df
            seed_summaries.append(summarize_seed(df, algo, seed))

    total_time = time.time() - start_suite_time
    print(f"\nAll experiments finished in {total_time/60:.2f} minutes.")

    # 1. Save Per-Seed Summary
    summary_df = pd.DataFrame(seed_summaries)
    summary_csv = os.path.join(output_dir, "seed_summaries.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved seed summaries to: {summary_csv}")

    # 2. Compute Aggregate Metrics
    agg_df = compute_aggregate_metrics(summary_df)
    agg_csv = os.path.join(output_dir, "aggregate_results.csv")
    agg_df.to_csv(agg_csv, index=False)
    print(f"Saved aggregate results to: {agg_csv}")
    print("\n" + "=" * 60)
    print("AGGREGATE RESULTS SUMMARY (Mean ± Std over 5 Seeds)")
    print("=" * 60)
    print(agg_df.to_string(index=False))

    # 3. Statistical Analysis (GGRL vs baselines)
    stat_df = run_statistical_tests(summary_df)
    stat_csv = os.path.join(output_dir, "statistical_tests.csv")
    stat_df.to_csv(stat_csv, index=False)
    print(f"\nSaved statistical test results to: {stat_csv}")
    print("\n" + "=" * 60)
    print("STATISTICAL COMPARISON (GGRL vs Baselines)")
    print("=" * 60)
    print(stat_df.to_string(index=False))

    # 4. Generate Publication-Quality Plots
    generate_comparative_plots(run_dfs, summary_df, plots_dir)
    print(f"Generated comparative plots in: {plots_dir}")


def summarize_seed(df, algo, seed):
    """Compute summary statistics for a single seed (last 20 episodes window & overall)."""
    # Evaluate convergence on final 20% of training (episodes 81-100)
    final_window = df.iloc[-20:] if len(df) >= 20 else df

    return {
        "Algorithm": algo.upper(),
        "Seed": seed,
        "Raw_Return_Mean_Overall": float(df["Raw_Return_Total"].mean()),
        "Raw_Return_Mean_Final": float(final_window["Raw_Return_Total"].mean()),
        "Raw_Return_Std_Final": float(final_window["Raw_Return_Total"].std()),
        "Compliance_Rate_Overall": float(pd.to_numeric(df["Compliance_Rate"], errors="coerce").mean()),
        "Compliance_Rate_Final": float(pd.to_numeric(final_window["Compliance_Rate"], errors="coerce").mean()),
        "Violation_Rate_Overall": float(pd.to_numeric(df["Violation_Rate"], errors="coerce").mean()),
        "Violation_Rate_Final": float(pd.to_numeric(final_window["Violation_Rate"], errors="coerce").mean()),
        "Collision_Events_Overall": float(df["Collision_Events"].mean()) if "Collision_Events" in df else 0.0,
        "Collision_Events_Final": float(final_window["Collision_Events"].mean()) if "Collision_Events" in final_window else 0.0,
        "Jains_Fairness_Cost_Final": float(final_window["Jains_Fairness"].mean()),
        "Jains_Fairness_Shifted_Final": float(final_window["Jains_Fairness_Shifted"].mean()) if "Jains_Fairness_Shifted" in final_window else float(final_window["Jains_Fairness"].mean()),
        "Policy_Entropy_Final": float(final_window["Policy_Entropy"].mean()),
    }


def compute_aggregate_metrics(summary_df):
    """Aggregate per-seed summaries into mean and std across 5 seeds."""
    records = []
    for algo in ALGORITHMS:
        sub = summary_df[summary_df["Algorithm"] == algo.upper()]
        n = len(sub)
        record = {
            "Algorithm": algo.upper(),
            "Seeds_Completed": n,
            "Final_Raw_Return_Mean": float(sub["Raw_Return_Mean_Final"].mean()),
            "Final_Raw_Return_Std": float(sub["Raw_Return_Mean_Final"].std()),
            "Final_Compliance_Mean": float(sub["Compliance_Rate_Final"].mean()),
            "Final_Compliance_Std": float(sub["Compliance_Rate_Final"].std()),
            "Final_Violation_Rate_Mean": float(sub["Violation_Rate_Final"].mean()),
            "Final_Violation_Rate_Std": float(sub["Violation_Rate_Final"].std()),
            "Final_Collision_Events_Mean": float(sub["Collision_Events_Final"].mean()),
            "Final_Collision_Events_Std": float(sub["Collision_Events_Final"].std()),
            "Final_Fairness_Cost_Mean": float(sub["Jains_Fairness_Cost_Final"].mean()),
            "Final_Fairness_Cost_Std": float(sub["Jains_Fairness_Cost_Final"].std()),
            "Final_Fairness_Shifted_Mean": float(sub["Jains_Fairness_Shifted_Final"].mean()),
            "Final_Fairness_Shifted_Std": float(sub["Jains_Fairness_Shifted_Final"].std()),
            "Final_Entropy_Mean": float(sub["Policy_Entropy_Final"].mean()),
        }
        records.append(record)
    return pd.DataFrame(records)


def run_statistical_tests(summary_df):
    """Perform Welch's t-test, Cohen's d, and Mann-Whitney U test between GGRL and baselines."""
    ggrl_sub = summary_df[summary_df["Algorithm"] == "GGRL"]
    ggrl_returns = ggrl_sub["Raw_Return_Mean_Final"].values
    ggrl_comp = ggrl_sub["Compliance_Rate_Final"].values

    records = []
    for base in ["MAPPO", "GNN_MARL", "CONSTRAINED_RL"]:
        base_sub = summary_df[summary_df["Algorithm"] == base]
        base_returns = base_sub["Raw_Return_Mean_Final"].values
        base_comp = base_sub["Compliance_Rate_Final"].values

        # Welch's t-test on raw returns
        t_stat_ret, p_val_ret = stats.ttest_ind(ggrl_returns, base_returns, equal_var=False)
        # Mann-Whitney U test
        u_stat_ret, p_val_mwu_ret = stats.mannwhitneyu(ggrl_returns, base_returns, alternative='two-sided')

        # Cohen's d for raw returns
        pooled_std_ret = np.sqrt((np.var(ggrl_returns, ddof=1) + np.var(base_returns, ddof=1)) / 2.0) + 1e-8
        cohen_d_ret = (np.mean(ggrl_returns) - np.mean(base_returns)) / pooled_std_ret

        # Welch's t-test on compliance
        t_stat_comp, p_val_comp = stats.ttest_ind(ggrl_comp, base_comp, equal_var=False)
        pooled_std_comp = np.sqrt((np.var(ggrl_comp, ddof=1) + np.var(base_comp, ddof=1)) / 2.0) + 1e-8
        cohen_d_comp = (np.mean(ggrl_comp) - np.mean(base_comp)) / pooled_std_comp

        records.append({
            "Comparison": f"GGRL vs {base}",
            "Return_Diff": float(np.mean(ggrl_returns) - np.mean(base_returns)),
            "Return_p_value_t": float(p_val_ret),
            "Return_p_value_MWU": float(p_val_mwu_ret),
            "Return_Cohen_d": float(cohen_d_ret),
            "Compliance_Diff": float(np.mean(ggrl_comp) - np.mean(base_comp)),
            "Compliance_p_value_t": float(p_val_comp),
            "Compliance_Cohen_d": float(cohen_d_comp),
            "Statistically_Significant_p05": bool(p_val_ret < 0.05 or p_val_comp < 0.05)
        })

    return pd.DataFrame(records)


def generate_comparative_plots(run_dfs, summary_df, plots_dir):
    """Generate smoothed learning curves and boxplot comparisons."""
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    # 1. Raw Return Learning Curves (Mean +- 95% CI across 5 seeds)
    plt.figure(figsize=(9, 5.5))
    colors = {"MAPPO": "#1f77b4", "GNN_MARL": "#ff7f0e", "CONSTRAINED_RL": "#2ca02c", "GGRL": "#d62728"}

    for algo in ALGORITHMS:
        algo_name = algo.upper()
        # Matrix of shape (5 seeds, 100 episodes)
        seed_matrices = []
        for seed in SEEDS:
            df = run_dfs[algo][seed]
            seed_matrices.append(df["Raw_Return_Total"].values[:EPISODES])
        matrix = np.array(seed_matrices)

        mean_curve = np.mean(matrix, axis=0)
        std_curve = np.std(matrix, axis=0)
        # Smooth with rolling window 5
        window = 5
        smooth_mean = np.convolve(mean_curve, np.ones(window)/window, mode='valid')
        smooth_std = np.convolve(std_curve, np.ones(window)/window, mode='valid')
        episodes_axis = np.arange(window, EPISODES + 1)

        plt.plot(episodes_axis, smooth_mean, label=algo_name, color=colors[algo_name], linewidth=2.5)
        plt.fill_between(
            episodes_axis,
            smooth_mean - smooth_std,
            smooth_mean + smooth_std,
            color=colors[algo_name],
            alpha=0.15
        )

    plt.title("Task Performance: Raw Environment Return in Simple Spread (5 Seeds)", fontsize=13, fontweight='bold')
    plt.xlabel("Training Episode", fontsize=11)
    plt.ylabel("Raw Total Return (Unaugmented)", fontsize=11)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    curve_path = os.path.join(plots_dir, "raw_return_learning_curves.png")
    plt.savefig(curve_path, dpi=300)
    plt.close()

    # 2. Compliance Rate Learning Curves
    plt.figure(figsize=(9, 5.5))
    for algo in ALGORITHMS:
        algo_name = algo.upper()
        seed_matrices = []
        for seed in SEEDS:
            df = run_dfs[algo][seed]
            comp_vals = pd.to_numeric(df["Compliance_Rate"], errors="coerce").fillna(0.0).values[:EPISODES]
            seed_matrices.append(comp_vals)
        matrix = np.array(seed_matrices)
        mean_curve = np.mean(matrix, axis=0)
        std_curve = np.std(matrix, axis=0)

        window = 5
        smooth_mean = np.convolve(mean_curve, np.ones(window)/window, mode='valid')
        smooth_std = np.convolve(std_curve, np.ones(window)/window, mode='valid')
        episodes_axis = np.arange(window, EPISODES + 1)

        plt.plot(episodes_axis, smooth_mean, label=algo_name, color=colors[algo_name], linewidth=2.5)
        plt.fill_between(
            episodes_axis,
            smooth_mean - smooth_std,
            smooth_mean + smooth_std,
            color=colors[algo_name],
            alpha=0.15
        )

    plt.title("Safety Governance: Physical Collision Compliance Rate (%) (5 Seeds)", fontsize=13, fontweight='bold')
    plt.xlabel("Training Episode", fontsize=11)
    plt.ylabel("Compliance Rate (%)", fontsize=11)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    comp_path = os.path.join(plots_dir, "compliance_rate_curves.png")
    plt.savefig(comp_path, dpi=300)
    plt.close()

    # 3. Bar Chart Comparison of Final Convergence (Mean +- Std)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    algos_ordered = [a.upper() for a in ALGORITHMS]
    palette = [colors[a] for a in algos_ordered]

    # Subplot A: Final Return
    ret_means = [summary_df[summary_df["Algorithm"] == a]["Raw_Return_Mean_Final"].mean() for a in algos_ordered]
    ret_stds = [summary_df[summary_df["Algorithm"] == a]["Raw_Return_Mean_Final"].std() for a in algos_ordered]
    axes[0].bar(algos_ordered, ret_means, yerr=ret_stds, capsize=4, color=palette, alpha=0.85)
    axes[0].set_title("Final Raw Return (Episodes 81-100)", fontsize=11, fontweight='bold')
    axes[0].set_ylabel("Total Return")
    axes[0].tick_params(axis='x', rotation=25)

    # Subplot B: Final Compliance
    comp_means = [summary_df[summary_df["Algorithm"] == a]["Compliance_Rate_Final"].mean() for a in algos_ordered]
    comp_stds = [summary_df[summary_df["Algorithm"] == a]["Compliance_Rate_Final"].std() for a in algos_ordered]
    axes[1].bar(algos_ordered, comp_means, yerr=comp_stds, capsize=4, color=palette, alpha=0.85)
    axes[1].set_title("Final Compliance Rate (%)", fontsize=11, fontweight='bold')
    axes[1].set_ylabel("Compliance (%)")
    axes[1].tick_params(axis='x', rotation=25)

    # Subplot C: Final Fairness (Cost Parity)
    fair_means = [summary_df[summary_df["Algorithm"] == a]["Jains_Fairness_Cost_Final"].mean() for a in algos_ordered]
    fair_stds = [summary_df[summary_df["Algorithm"] == a]["Jains_Fairness_Cost_Final"].std() for a in algos_ordered]
    axes[2].bar(algos_ordered, fair_means, yerr=fair_stds, capsize=4, color=palette, alpha=0.85)
    axes[2].set_title("Final Jain's Fairness (Cost Parity)", fontsize=11, fontweight='bold')
    axes[2].set_ylabel("Jain's Index")
    axes[2].set_ylim(0.85, 1.01)
    axes[2].tick_params(axis='x', rotation=25)

    plt.tight_layout()
    bar_path = os.path.join(plots_dir, "comparative_summary_bars.png")
    plt.savefig(bar_path, dpi=300)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="results_phase3")
    args = parser.parse_args()
    run_phase3_suite(output_dir=args.output_dir)

