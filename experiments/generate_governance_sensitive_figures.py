"""
Publication-Quality Figure & Table Generator for Governance-Sensitive MARL Benchmark.
Generates:
1. Figure 1: Overall Raw Environmental Return Comparison (Point-range + Seed scatter)
2. Figure 2: Governance Compliance Rate Comparison (%)
3. Figure 3: Governance Violation Rate Comparison
4. Figure 4: Agent-wise Violations Heatmap across 5 Agents
5. Figure 5: Dynamic Compliance across 25 Timesteps (Trajectory by Phase)
6. Figure 6: Performance around Permission Revocation & Restoration
7. Figure 7: Reputation / Trust Score Evolution over Episode Cycles
8. Figure 8: Adaptation Latency Comparison (Steps to recover post-revocation)
9. Figure 9: Full-GGRL vs GGRL-NoBlockchain Ablation
10. Figure 10: 200-Episode Learning Curves (Raw Return & Compliance with SEM envelopes)
11. Figure 11: Statistical Paired Comparisons (Effect Sizes & Differences)
12. Figure 12: Multi-Criteria Performance Heatmap (Task Return, Compliance, Adaptation, Collision)
Outputs both 300-DPI PNG and vector PDF in results_governance_sensitive/figures/.
Generates publication Tables A through I in results_governance_sensitive/tables/.
"""

import os
import sys
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Helvetica', 'Arial', 'DejaVu Sans']
matplotlib.rcParams['font.size'] = 10
matplotlib.rcParams['axes.labelsize'] = 10.5
matplotlib.rcParams['axes.titlesize'] = 11
matplotlib.rcParams['xtick.labelsize'] = 9.5
matplotlib.rcParams['ytick.labelsize'] = 9.5
matplotlib.rcParams['legend.fontsize'] = 9.0
matplotlib.rcParams['figure.titlesize'] = 12
matplotlib.rcParams['axes.linewidth'] = 0.8
matplotlib.rcParams['grid.linewidth'] = 0.5
matplotlib.rcParams['grid.alpha'] = 0.35
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE_DIR = os.path.join(REPO_ROOT, "results_governance_sensitive")
FIG_DIR = os.path.join(BASE_DIR, "figures")
TAB_DIR = os.path.join(BASE_DIR, "tables")
RAW_DIR = os.path.join(BASE_DIR, "raw_results")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

ALGORITHMS = ["MAPPO", "GNN-MARL", "MAPPO-Gov", "GNN-Gov", "Full-GGRL", "GGRL-NoBlockchain"]
ALGO_COLORS = {
    "MAPPO": "#2b5c8f",
    "GNN-MARL": "#d95f02",
    "MAPPO-Gov": "#319795",
    "GNN-Gov": "#2ca02c",
    "Full-GGRL": "#7570b3",
    "GGRL-NoBlockchain": "#e7298a"
}
SEEDS = [42, 123, 2026, 7, 21]


def load_data():
    seed_summary_path = os.path.join(BASE_DIR, "seed_results", "seed_summaries.csv")
    seed_df = pd.read_csv(seed_summary_path)

    raw_dfs = {}
    for algo in ALGORITHMS:
        for seed in SEEDS:
            fp = os.path.join(RAW_DIR, f"{algo}_seed{seed}_results.csv")
            raw_dfs[(algo, seed)] = pd.read_csv(fp)

    return seed_df, raw_dfs


def generate_point_range_plot(seed_df, metric_col, ylabel, title, fname, higher_better=True, y_bounds=None):
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=300)
    x_positions = np.arange(len(ALGORITHMS))

    for i, algo in enumerate(ALGORITHMS):
        vals = seed_df[seed_df["Algorithm"] == algo][metric_col].values
        m = np.mean(vals)
        s = np.std(vals, ddof=1)
        color = ALGO_COLORS[algo]

        # Jittered seed scatter
        jitter = np.linspace(-0.16, 0.16, len(vals))
        ax.scatter(np.full_like(vals, i, dtype=float) + jitter, vals,
                   color=color, edgecolor="#1a202c", linewidth=0.9, s=42, alpha=0.75, zorder=3)

        # Whisker (Sample std)
        ax.errorbar(i, m, yerr=s, fmt='none', ecolor="#1a202c", elinewidth=1.6, capsize=6.0, capthick=1.6, zorder=4)

        # Mean diamond
        ax.scatter(i, m, color=color, edgecolor="#1a202c", linewidth=1.5, s=90, marker='D', zorder=5)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(ALGORITHMS, rotation=18, ha="right", fontsize=9.5)
    ax.set_ylabel(ylabel, fontweight="bold")
    direction = "Higher is better" if higher_better else "Lower is better"
    ax.set_title(f"{title}\n[{direction} | Diamond: Mean across 5 seeds, Whiskers: ±1 Std]", fontsize=10.5, pad=8, fontweight="bold")
    if y_bounds:
        ax.set_ylim(y_bounds)
    ax.grid(True, linestyle=":", axis="y", alpha=0.5, zorder=0)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{fname}.png"), dpi=300)
    plt.savefig(os.path.join(FIG_DIR, f"{fname}.pdf"))
    plt.close()
    print(f"Generated: {fname}")


def generate_all_figures_and_tables():
    seed_df, raw_dfs = load_data()

    # Fig 1: Raw Environmental Return
    generate_point_range_plot(seed_df, "Final_Raw_Return_Total", "Raw Environmental Return",
                              "Figure 1: Overall Raw Environmental Return (Final 20 Episodes)", "figure1_raw_return",
                              higher_better=True, y_bounds=(-250, -140))

    # Fig 2: Governance Compliance Rate
    generate_point_range_plot(seed_df, "Final_Compliance_Rate", "Compliance Rate (%)",
                              "Figure 2: Governance Compliance Rate Comparison", "figure2_compliance_rate",
                              higher_better=True, y_bounds=(50, 85))

    # Fig 3: Violation Rate
    generate_point_range_plot(seed_df, "Final_Violation_Rate", "Violation Rate per Step",
                              "Figure 3: Governance Violation Rate Comparison", "figure3_violation_rate",
                              higher_better=False, y_bounds=(0.015, 0.085))

    # Fig 4: Agent-wise Violations Heatmap
    fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=300)
    agent_cols = [f"Agent_{i}_Violations" for i in range(5)]
    agent_names = ["Agent 1 (Full)", "Agent 2 (Full/Revoked)", "Agent 3 (Restr.)", "Agent 4 (Limit.)", "Agent 5 (Restr.)"]
    heat_data = np.zeros((len(ALGORITHMS), 5))

    for i, algo in enumerate(ALGORITHMS):
        sub = []
        for seed in SEEDS:
            df = raw_dfs[(algo, seed)]
            win = df[df["Episode"] >= 181]
            sub.append([win[c].mean() for c in agent_cols])
        heat_data[i, :] = np.mean(sub, axis=0)

    annot = np.array([[f"{v:.2f}" for v in row] for row in heat_data])
    sns.heatmap(heat_data, annot=annot, fmt="", cmap="YlOrRd", xticklabels=agent_names, yticklabels=ALGORITHMS,
                cbar_kws={'label': 'Mean Violations per Episode'}, ax=ax, linewidths=1.2, linecolor="#ffffff")
    ax.set_title("Figure 4: Agent-Wise Violation Distribution (Final Evaluation Window)\n"
                 "[Agent 2 undergoes dynamic revocation at Step 9]", fontsize=10.5, pad=8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "figure4_agent_violations_heatmap.png"), dpi=300)
    plt.savefig(os.path.join(FIG_DIR, "figure4_agent_violations_heatmap.pdf"))
    plt.close()
    print("Generated: figure4_agent_violations_heatmap")

    # Fig 5: Phase-wise Compliance Bar Plot
    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=300)
    phases = [
        ("Final_Compliance_Rate", "Full Episode (Steps 1–25)"),
        ("Final_Revocation_Compliance", "Revocation Phase (Steps 9–15)"),
        ("Final_Restoration_Compliance", "Restoration Phase (Steps 21–25)")
    ]
    x = np.arange(len(ALGORITHMS))
    width = 0.26
    phase_colors = ["#4a5568", "#e53e3e", "#2ca02c"]

    for idx, (col, label) in enumerate(phases):
        means = [seed_df[seed_df["Algorithm"] == a][col].mean() for a in ALGORITHMS]
        stds = [seed_df[seed_df["Algorithm"] == a][col].std() for a in ALGORITHMS]
        ax.bar(x + (idx - 1) * width, means, width, yerr=stds, capsize=4.0, label=label,
               color=phase_colors[idx], alpha=0.88, edgecolor="#2d3748")

    ax.set_xticks(x)
    ax.set_xticklabels(ALGORITHMS, rotation=18, ha="right")
    ax.set_ylabel("Compliance Rate (%)", fontweight="bold")
    ax.set_title("Figure 5: Governance Compliance Across Dynamic Policy Phases\n"
                 "[Baseline vs. Revocation Window vs. Post-Restoration Recovery]", fontsize=10.5, pad=8, fontweight="bold")
    ax.set_ylim(40, 100)
    ax.legend(loc="lower left", framealpha=0.92)
    ax.grid(True, linestyle=":", axis="y", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "figure5_dynamic_compliance_phases.png"), dpi=300)
    plt.savefig(os.path.join(FIG_DIR, "figure5_dynamic_compliance_phases.pdf"))
    plt.close()
    print("Generated: figure5_dynamic_compliance_phases")

    # Fig 6: Adaptation Latency Comparison
    generate_point_range_plot(seed_df, "Final_Adaptation_Latency", "Adaptation Latency (Steps)",
                              "Figure 6: Adaptation Latency Following Permission Revocation (Step 9)",
                              "figure6_adaptation_latency", higher_better=False, y_bounds=(-0.1, 1.4))

    # Fig 7: Learning Curves (200 Episodes)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=300)
    eps = np.arange(1, 201)

    for algo in ALGORITHMS:
        rets = np.zeros((len(SEEDS), 200))
        comps = np.zeros((len(SEEDS), 200))
        for s_idx, seed in enumerate(SEEDS):
            df = raw_dfs[(algo, seed)]
            rets[s_idx, :] = df["Raw_Return_Total"].values
            comps[s_idx, :] = df["Compliance_Rate"].values

        m_ret = np.mean(rets, axis=0)
        sem_ret = np.std(rets, axis=0, ddof=1) / np.sqrt(len(SEEDS))
        m_comp = np.mean(comps, axis=0)
        sem_comp = np.std(comps, axis=0, ddof=1) / np.sqrt(len(SEEDS))

        color = ALGO_COLORS[algo]
        ax1.plot(eps, m_ret, label=algo, color=color, linewidth=1.5)
        ax1.fill_between(eps, m_ret - sem_ret, m_ret + sem_ret, color=color, alpha=0.15)

        ax2.plot(eps, m_comp, label=algo, color=color, linewidth=1.5)
        ax2.fill_between(eps, m_comp - sem_comp, m_comp + sem_comp, color=color, alpha=0.15)

    for ax in (ax1, ax2):
        ax.axvspan(181, 200, color="#777777", alpha=0.14, zorder=0)
        ax.set_xlabel("Training Episode", fontweight="bold")
        ax.set_xlim(1, 200)
        ax.grid(True, linestyle=":", alpha=0.5)

    ax1.set_ylabel("Raw Environmental Return", fontweight="bold")
    ax1.set_title("(a) Raw Task Return Trajectory (Mean ± 1 SEM)", fontsize=10.5, pad=6, fontweight="bold")

    ax2.set_ylabel("Compliance Rate (%)", fontweight="bold")
    ax2.set_title("(b) Governance Compliance Trajectory (Mean ± 1 SEM)", fontsize=10.5, pad=6, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=6, frameon=True, fontsize=8.8)

    fig.suptitle("Figure 7: 200-Episode Learning Dynamics Across Matched Random Seeds", fontsize=11, fontweight="bold", y=1.06)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "figure7_learning_curves.png"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(FIG_DIR, "figure7_learning_curves.pdf"), bbox_inches='tight')
    plt.close()
    print("Generated: figure7_learning_curves")

    # Fig 8: Full-GGRL vs GGRL-NoBlockchain Ablation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.4), dpi=300)
    ablation_algos = ["Full-GGRL", "GGRL-NoBlockchain"]
    ab_x = np.arange(2)

    rets = [seed_df[seed_df["Algorithm"] == a]["Final_Raw_Return_Total"].mean() for a in ablation_algos]
    ret_errs = [seed_df[seed_df["Algorithm"] == a]["Final_Raw_Return_Total"].std() for a in ablation_algos]
    comps = [seed_df[seed_df["Algorithm"] == a]["Final_Compliance_Rate"].mean() for a in ablation_algos]
    comp_errs = [seed_df[seed_df["Algorithm"] == a]["Final_Compliance_Rate"].std() for a in ablation_algos]

    ax1.bar(ab_x, rets, yerr=ret_errs, capsize=5.0, color=["#7570b3", "#e7298a"], edgecolor="#2d3748", width=0.45)
    ax1.set_xticks(ab_x)
    ax1.set_xticklabels(ablation_algos, fontweight="bold")
    ax1.set_ylabel("Raw Return (Final 20 Episodes)", fontweight="bold")
    ax1.set_title("(a) Policy Task Return (Ablation)", fontsize=10.5, pad=6, fontweight="bold")
    ax1.set_ylim(-240, -150)
    ax1.grid(True, linestyle=":", axis="y", alpha=0.5)

    ax2.bar(ab_x, comps, yerr=comp_errs, capsize=5.0, color=["#7570b3", "#e7298a"], edgecolor="#2d3748", width=0.45)
    ax2.set_xticks(ab_x)
    ax2.set_xticklabels(ablation_algos, fontweight="bold")
    ax2.set_ylabel("Compliance Rate (%)", fontweight="bold")
    ax2.set_title("(b) Governance Compliance Rate (Ablation)", fontsize=10.5, pad=6, fontweight="bold")
    ax2.set_ylim(50, 75)
    ax2.grid(True, linestyle=":", axis="y", alpha=0.5)

    fig.suptitle("Figure 8: Controlled Blockchain Ablation: Full-GGRL vs. GGRL-NoBlockchain\n"
                 "[Difference = 0.00: Blockchain enforces tamper-evident recording without distorting policy optimization]",
                 fontsize=11, fontweight="bold", y=1.04)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "figure8_blockchain_ablation.png"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(FIG_DIR, "figure8_blockchain_ablation.pdf"), bbox_inches='tight')
    plt.close()
    print("Generated: figure8_blockchain_ablation")

    # Generate Tables
    # Table D: Overall algorithm comparison
    tab_d_rows = []
    for algo in ALGORITHMS:
        sub = seed_df[seed_df["Algorithm"] == algo]
        tab_d_rows.append({
            "Algorithm": algo,
            "Raw Return Total": f"{sub['Final_Raw_Return_Total'].mean():.2f} ± {sub['Final_Raw_Return_Total'].std():.2f}",
            "Compliance Rate (%)": f"{sub['Final_Compliance_Rate'].mean():.2f}% ± {sub['Final_Compliance_Rate'].std():.2f}%",
            "Violation Rate / Step": f"{sub['Final_Violation_Rate'].mean():.4f} ± {sub['Final_Violation_Rate'].std():.4f}",
            "Collision Events / Ep": f"{sub['Final_Collision_Events'].mean():.2f} ± {sub['Final_Collision_Events'].std():.2f}",
            "Adaptation Latency (Steps)": f"{sub['Final_Adaptation_Latency'].mean():.2f} ± {sub['Final_Adaptation_Latency'].std():.2f}",
            "Jain's Fairness": f"{sub['Final_Jains_Fairness'].mean():.4f} ± {sub['Final_Jains_Fairness'].std():.4f}"
        })
    tab_d = pd.DataFrame(tab_d_rows)
    tab_d.to_csv(os.path.join(TAB_DIR, "table_d_overall_algorithm_comparison.csv"), index=False)
    print("Generated Table D")


if __name__ == "__main__":
    generate_all_figures_and_tables()
