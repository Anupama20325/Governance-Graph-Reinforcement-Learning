"""
Generate verified aggregate tables, paired statistical tests, and publication-quality
figures for the completed Option B 250k x 5-seed benchmark.
All outputs saved strictly inside results_option_b/full_250k/analysis/ and figures/.
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BASE = "results_option_b/full_250k"
ANALYSIS_DIR = os.path.join(BASE, "analysis")
FIG_DIR = os.path.join(BASE, "figures")
os.makedirs(ANALYSIS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

ALGOS = ["MAPPO", "MAPPO-Gov", "GNN-MARL", "GNN-Gov", "GGRL-NoBlockchain", "Full-GGRL"]
SEEDS = [42, 123, 2026, 7, 21]
COLORS = {
    "MAPPO": "#1f77b4",
    "MAPPO-Gov": "#17becf",
    "GNN-MARL": "#ff7f0e",
    "GNN-Gov": "#d62728",
    "GGRL-NoBlockchain": "#2ca02c",
    "Full-GGRL": "#9467bd",
}
LINESTYLES = {
    "MAPPO": "-",
    "MAPPO-Gov": "--",
    "GNN-MARL": "-",
    "GNN-Gov": "--",
    "GGRL-NoBlockchain": "-",
    "Full-GGRL": ":",
}

sm = pd.read_csv(os.path.join(BASE, "test_results_summary.csv"))
ps = pd.read_csv(os.path.join(BASE, "test_results_per_seed.csv"))

# 1. Aggregate summary CSV (all checkpoint types)
agg_rows = []
metric_cols = [
    "eval_raw_return", "eval_train_return", "eval_compliance_pct",
    "eval_violation_rate", "eval_total_violations", "eval_unauthorized_entries",
    "eval_attempted_entries", "eval_total_warnings", "eval_collisions",
    "eval_compliance_initial", "eval_compliance_revocation",
    "eval_compliance_rep_update", "eval_compliance_restoration",
    "eval_adaptation_latency", "eval_landmark_coverage_rate",
    "eval_avg_landmark_distance", "eval_jains_fairness",
    "eval_agent_0_violations", "eval_agent_1_violations",
    "eval_agent_2_violations", "eval_agent_3_violations",
    "eval_agent_4_violations", "Elapsed_Seconds",
]
for ctype in ["milestone_100000", "milestone_150000", "milestone_200000", "milestone_250000", "final", "best_val"]:
    for algo in ALGOS:
        sub = sm[(sm.Checkpoint_Type == ctype) & (sm.Algorithm == algo)]
        row = {"Checkpoint_Type": ctype, "Algorithm": algo, "n_seeds": len(sub)}
        for col in metric_cols:
            row[f"{col}_mean"] = float(sub[col].mean())
            row[f"{col}_std"] = float(sub[col].std(ddof=1))
        agg_rows.append(row)
pd.DataFrame(agg_rows).to_csv(os.path.join(ANALYSIS_DIR, "aggregate_results.csv"), index=False)

# Save per-seed final CSV cleanly
fin = sm[sm.Checkpoint_Type == "final"].sort_values(["Algorithm", "Seed"])
fin.to_csv(os.path.join(ANALYSIS_DIR, "per_seed_final_results.csv"), index=False)

# 2. Paired statistical tests (GGRL-NoBlockchain vs 4 distinct baselines, final @ 250k)
g_df = fin[fin.Algorithm == "GGRL-NoBlockchain"].sort_values("Seed")
baselines = ["MAPPO", "MAPPO-Gov", "GNN-MARL", "GNN-Gov"]
stat_metrics = [
    ("eval_raw_return", "Raw Return"),
    ("eval_train_return", "Train Return"),
    ("eval_compliance_pct", "Compliance (%)"),
    ("eval_violation_rate", "Violation Rate"),
    ("eval_collisions", "Collisions"),
    ("eval_compliance_revocation", "Revocation Compliance (%)"),
    ("eval_compliance_restoration", "Restoration Compliance (%)"),
    ("eval_adaptation_latency", "Adaptation Latency"),
    ("eval_landmark_coverage_rate", "Landmark Coverage (%)"),
    ("eval_jains_fairness", "Jain Fairness"),
]
stat_rows = []
for mcol, mlabel in stat_metrics:
    tmp = []
    raw_p = []
    for b in baselines:
        b_df = fin[fin.Algorithm == b].sort_values("Seed")
        diff = g_df[mcol].values - b_df[mcol].values
        md = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1))
        se = sd / np.sqrt(len(diff))
        lo, hi = stats.t.interval(0.95, df=len(diff) - 1, loc=md, scale=se) if se > 0 else (md, md)
        t_s, p_t = stats.ttest_rel(g_df[mcol].values, b_df[mcol].values)
        try:
            w_s, p_w = stats.wilcoxon(diff)
        except Exception:
            w_s, p_w = np.nan, 1.0
        dz = md / sd if sd > 0 else 0.0
        raw_p.append(float(p_t))
        tmp.append({
            "Comparison": f"GGRL vs {b}",
            "Metric": mlabel,
            "Mean_Diff": md,
            "Std_Diff": sd,
            "CI95_Low": float(lo),
            "CI95_High": float(hi),
            "t_stat": float(t_s),
            "p_ttest": float(p_t),
            "Wilcoxon_W": float(w_s) if not np.isnan(w_s) else None,
            "p_wilcoxon": float(p_w),
            "Cohens_dz": float(dz),
        })
    # Holm-Bonferroni correction within metric across 4 baselines
    order = np.argsort(raw_p)
    holm = np.zeros(len(raw_p))
    prev = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, raw_p[idx] * (len(raw_p) - rank))
        adj = max(adj, prev)
        holm[idx] = adj
        prev = adj
    for r, ph in zip(tmp, holm):
        r["p_holm"] = float(ph)
        r["Significant_Holm_05"] = bool(ph < 0.05)
        stat_rows.append(r)
pd.DataFrame(stat_rows).to_csv(os.path.join(ANALYSIS_DIR, "paired_statistical_tests.csv"), index=False)

# 3. Load eval & train CSVs (binned every 10k steps for smooth plots)
eval_dfs = []
train_bins = []
diag_rows = []
for algo in ALGOS:
    for seed in SEEDS:
        ev = pd.read_csv(os.path.join(BASE, f"{algo}_seed{seed}_eval.csv"))
        eval_dfs.append(ev)
        tr = pd.read_csv(os.path.join(BASE, f"{algo}_seed{seed}_train.csv"))
        post = tr[tr.Episode >= 4]
        diag_rows.append({
            "Algorithm": algo,
            "Seed": seed,
            "Actor_Loss_Mean": float(post.Actor_Loss.mean()),
            "Critic_Loss_Mean": float(post.Critic_Loss.mean()),
            "Critic_Loss_Final1k": float(post.Critic_Loss.iloc[-1000:].mean()),
            "Entropy_Start": float(tr.Train_Entropy.iloc[:100].mean()),
            "Entropy_End": float(tr.Train_Entropy.iloc[-100:].mean()),
            "Grad_Actor_Pre_Mean": float(post.Grad_Norm_Actor_Pre.mean()),
            "Grad_Actor_Post_Mean": float(post.Grad_Norm_Actor_Post.mean()),
            "Grad_Shared_Pre_Mean": float(post.Grad_Norm_Shared_Pre.mean()),
            "Grad_Shared_Post_Mean": float(post.Grad_Norm_Shared_Post.mean()),
            "Grad_Critic_Pre_Mean": float(post.Grad_Norm_Critic_Pre.mean()),
            "Grad_Critic_Post_Mean": float(post.Grad_Norm_Critic_Post.mean()),
        })
        tr["TS_Bin"] = ((tr["Timesteps"] - 1) // 10000 + 1) * 10000
        g = tr.groupby("TS_Bin", as_index=False)[
            ["Train_Raw_Return", "Train_Entropy", "Actor_Loss", "Critic_Loss",
             "Grad_Norm_Actor_Pre", "Grad_Norm_Actor_Post",
             "Grad_Norm_Shared_Pre", "Grad_Norm_Shared_Post",
             "Grad_Norm_Critic_Pre", "Grad_Norm_Critic_Post"]
        ].mean()
        g["Algorithm"] = algo
        g["Seed"] = seed
        train_bins.append(g)

all_ev = pd.concat(eval_dfs, ignore_index=True)
all_tb = pd.concat(train_bins, ignore_index=True)
pd.DataFrame(diag_rows).to_csv(os.path.join(ANALYSIS_DIR, "training_diagnostics_summary.csv"), index=False)

# Note: Full-GGRL and GGRL-NoBlockchain have 0.00e+00 identical trajectories; plot distinctly with dotted line

def savefig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

# Figure 1: Deterministic Validation Learning Curves (25k..250k) + Entropy
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
panels = [
    (axes[0, 0], all_ev, "Timesteps", "eval_raw_return", "(a) Validation Raw Return (↑ better)", "Raw Return"),
    (axes[0, 1], all_ev, "Timesteps", "eval_compliance_pct", "(b) Validation Compliance (%) (↑ better)", "Compliance (%)"),
    (axes[1, 0], all_ev, "Timesteps", "eval_violation_rate", "(c) Validation Violation Rate (↓ better)", "Violations / Agent-Step"),
    (axes[1, 1], all_tb, "TS_Bin", "Train_Entropy", "(d) Training Policy Entropy", "Shannon Entropy"),
]
for ax, df, xcol, ycol, title, ylabel in panels:
    for algo in ALGOS:
        sub = df[df.Algorithm == algo]
        grp = sub.groupby(xcol)[ycol]
        m = grp.mean()
        s = grp.std(ddof=1).fillna(0.0)
        xs = m.index / 1000.0
        ax.plot(xs, m.values, label=algo, color=COLORS[algo], linestyle=LINESTYLES[algo], lw=1.8)
        ax.fill_between(xs, m.values - s.values, m.values + s.values, color=COLORS[algo], alpha=0.10)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Timesteps (×1,000)")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", alpha=0.5)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Option B 250k Benchmark: Learning Dynamics (Mean ± SD, n=5 Matched Seeds)", y=1.06, fontsize=13, fontweight="bold")
plt.tight_layout()
savefig(fig, "fig1_learning_curves")

# Figure 2: Final Held-Out Test Dot-and-Whisker (5 seeds)
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
short = ["MAPPO", "MAPPO-\nGov", "GNN-\nMARL", "GNN-\nGov", "GGRL-\nNoBC", "Full-\nGGRL"]
rng = np.random.default_rng(42)
panels2 = [
    (axes[0, 0], "eval_raw_return", "(a) Raw Environmental Return (↑ better)", "Raw Return"),
    (axes[0, 1], "eval_compliance_pct", "(b) Governance Compliance % (↑ better)", "Compliance (%)"),
    (axes[1, 0], "eval_violation_rate", "(c) Violation Rate / Agent-Step (↓ better)", "Violation Rate"),
    (axes[1, 1], "eval_adaptation_latency", "(d) Revocation Adaptation Latency (↓ better)", "Steps"),
]
for ax, col, title, ylabel in panels2:
    xs = np.arange(len(ALGOS))
    for i, algo in enumerate(ALGOS):
        vals = fin[fin.Algorithm == algo][col].values
        m, s = np.mean(vals), np.std(vals, ddof=1)
        ax.errorbar(i, m, yerr=s, fmt="D", color=COLORS[algo], markersize=7, capsize=5, lw=1.8, zorder=4)
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(i + jitter, vals, color=COLORS[algo], alpha=0.55, s=36, edgecolor="black", linewidth=0.4, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels(short, fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
fig.suptitle("Final Held-Out Test Performance at 250k Timesteps (10 TEST_SEEDS, n=5 Matched Seeds)", y=1.02, fontsize=13, fontweight="bold")
plt.tight_layout()
savefig(fig, "fig2_final_comparison")

# Figure 3: Phase-wise Compliance Breakdown
fig, ax = plt.subplots(figsize=(11, 5))
phases = [
    ("eval_compliance_initial", "INITIAL (1–8)"),
    ("eval_compliance_revocation", "REVOCATION (9–15)"),
    ("eval_compliance_rep_update", "REP_UPDATE (16–20)"),
    ("eval_compliance_restoration", "RESTORATION (21–25)"),
]
x = np.arange(len(phases))
w = 0.13
for i, algo in enumerate(ALGOS):
    means = [fin[fin.Algorithm == algo][p[0]].mean() for p in phases]
    stds = [fin[fin.Algorithm == algo][p[0]].std(ddof=1) for p in phases]
    ax.bar(x + (i - 2.5) * w, means, w, yerr=stds, capsize=2, label=algo, color=COLORS[algo], alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels([p[1] for p in phases], fontsize=10)
ax.set_ylabel("Compliance (%)")
ax.set_ylim(0, 108)
ax.set_title("Phase-Wise Governance Compliance at 250k Timesteps (Mean ± SD, n=5 Seeds)", fontsize=12, fontweight="bold")
ax.legend(ncol=3, fontsize=8.5, loc="lower right")
ax.grid(axis="y", linestyle=":", alpha=0.5)
plt.tight_layout()
savefig(fig, "fig3_governance_phases")

# Figure 4: Loss & Separated Gradient-Norm Diagnostics
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, col, title, ylabel in [
    (axes[0], "Critic_Loss", "(a) Critic Loss (0.5 × MSE)", "Scaled MSE Loss"),
    (axes[1], "Grad_Norm_Actor_Post", "(b) Actor-Head Post-Clip Grad Norm", "L2 Norm (max 0.5)"),
    (axes[2], "Grad_Norm_Shared_Pre", "(c) Shared-Encoder Pre-Clip Grad Norm", "L2 Norm"),
]:
    for algo in ALGOS:
        sub = all_tb[all_tb.Algorithm == algo]
        m = sub.groupby("TS_Bin")[col].mean()
        ax.plot(m.index / 1000.0, m.values, label=algo, color=COLORS[algo], linestyle=LINESTYLES[algo], lw=1.6)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Timesteps (×1,000)")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", alpha=0.5)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, 1.06))
plt.tight_layout()
savefig(fig, "fig4_gradient_and_loss_diagnostics")

# Figure 5: Per-Agent Violations Heatmap
agent_cols = [f"eval_agent_{i}_violations" for i in range(5)]
mat = np.array([[fin[fin.Algorithm == a][c].mean() for c in agent_cols] for a in ALGOS])
fig, ax = plt.subplots(figsize=(8, 4.8))
im = ax.imshow(mat, cmap="YlOrRd", aspect="auto")
ax.set_xticks(range(5))
ax.set_xticklabels(["agent_0\n(FULL)", "agent_1\n(REV@9)", "agent_2\n(RESTR)", "agent_3\n(LIMIT)", "agent_4\n(RESTR)"], fontsize=9)
ax.set_yticks(range(len(ALGOS)))
ax.set_yticklabels(ALGOS, fontsize=9)
for r in range(len(ALGOS)):
    for c in range(5):
        ax.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if mat[r, c] > mat.max() * 0.6 else "black")
fig.colorbar(im, ax=ax, label="Mean Violations per Episode")
ax.set_title("Per-Agent Violations per Episode at 250k Timesteps (10 TEST_SEEDS × 5 Seeds)", fontsize=11, fontweight="bold")
plt.tight_layout()
savefig(fig, "fig5_agent_violations_heatmap")

print(f"Saved analysis CSVs to {ANALYSIS_DIR}/ and figures to {FIG_DIR}/")
