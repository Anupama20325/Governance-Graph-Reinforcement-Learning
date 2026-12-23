"""
Generate all parameter-sharing analysis figures.
Input:  results_phase1_remediation/parameter_sharing/parameter_sharing_results.csv
Output: results_phase1_remediation/figures/parameter_sharing/  (PNG + PDF)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# ── paths ────────────────────────────────────────────────────────────────────
CSV_PATH = "results_phase1_remediation/parameter_sharing/parameter_sharing_results.csv"
OUT_DIR  = "results_phase1_remediation/figures/parameter_sharing"
os.makedirs(OUT_DIR, exist_ok=True)

# ── load data ────────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
df["Mode"] = df["Mode"].str.strip()

MODES      = ["A_independent", "B_shared_id", "C_shared_id_perm"]
MODE_LABELS = {
    "A_independent":   "A: Independent",
    "B_shared_id":     "B: Shared (ID)",
    "C_shared_id_perm":"C: Shared+Perm",
}
COLORS = {
    "A_independent":   "#2196F3",   # blue
    "B_shared_id":     "#FF9800",   # orange
    "C_shared_id_perm":"#4CAF50",   # green
}
SEEDS = sorted(df["Seed"].unique())
SEED_MARKERS = {42: "o", 123: "s", 2026: "^"}

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"),
                    dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}")

# ── aggregate statistics ─────────────────────────────────────────────────────
agg = df.groupby("Mode").agg(
    mean_return=("Test_Raw_Return",      "mean"),
    std_return =("Test_Raw_Return",      "std"),
    mean_comp  =("Test_Compliance_Pct",  "mean"),
    std_comp   =("Test_Compliance_Pct",  "std"),
    n_params   =("Total_Parameters",     "first"),
    mean_time  =("Train_Seconds",        "mean"),
).reindex(MODES)

x       = np.arange(len(MODES))
xlabels = [MODE_LABELS[m] for m in MODES]
BAR_W   = 0.5

# ═══════════════════════════════════════════════════════════════════════════
# Figure 1 — Mean test return ± std, seed dots
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(x, agg["mean_return"], BAR_W,
              color=[COLORS[m] for m in MODES], alpha=0.75,
              yerr=agg["std_return"], capsize=5, error_kw={"linewidth":1.5})
for i, mode in enumerate(MODES):
    sub = df[df["Mode"] == mode]
    for _, row in sub.iterrows():
        ax.scatter(i, row["Test_Raw_Return"],
                   color="black", s=50, zorder=5,
                   marker=SEED_MARKERS[row["Seed"]],
                   label=f"seed {row['Seed']}" if i == 0 else "")
ax.set_xticks(x); ax.set_xticklabels(xlabels)
ax.set_ylabel("Mean Test Raw Return (↑ better)")
ax.set_title("Figure 1: Test Raw Return by Parameter-Sharing Mode\n(3 seeds, 25k timesteps each)")
ax.axhline(0, color="gray", linewidth=0.6, linestyle="--")
# legend for seed markers
seed_handles = [Line2D([0],[0], marker=SEED_MARKERS[s], color="black",
                        linestyle="None", markersize=7, label=f"seed {s}") for s in SEEDS]
ax.legend(handles=seed_handles, fontsize=9, loc="lower right")
ax.grid(axis="y", alpha=0.3)
save(fig, "fig1_test_return")

# ═══════════════════════════════════════════════════════════════════════════
# Figure 2 — Compliance % ± std, seed dots
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 5))
ax.bar(x, agg["mean_comp"], BAR_W,
       color=[COLORS[m] for m in MODES], alpha=0.75,
       yerr=agg["std_comp"], capsize=5, error_kw={"linewidth":1.5})
for i, mode in enumerate(MODES):
    sub = df[df["Mode"] == mode]
    for _, row in sub.iterrows():
        ax.scatter(i, row["Test_Compliance_Pct"],
                   color="black", s=50, zorder=5,
                   marker=SEED_MARKERS[row["Seed"]])
ax.set_xticks(x); ax.set_xticklabels(xlabels)
ax.set_ylabel("Mean Governance Compliance (%)")
ax.set_title("Figure 2: Governance Compliance by Parameter-Sharing Mode\n(3 seeds, 25k timesteps each)")
ax.set_ylim(0, 105)
ax.axhline(100, color="gray", linewidth=0.6, linestyle="--")
seed_handles = [Line2D([0],[0], marker=SEED_MARKERS[s], color="black",
                        linestyle="None", markersize=7, label=f"seed {s}") for s in SEEDS]
ax.legend(handles=seed_handles, fontsize=9, loc="upper right")
ax.grid(axis="y", alpha=0.3)
save(fig, "fig2_compliance")

# ═══════════════════════════════════════════════════════════════════════════
# Figure 3 — Parameter count per mode
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(6, 4))
param_vals = [agg.loc[m, "n_params"] for m in MODES]
ax.bar(x, param_vals, BAR_W, color=[COLORS[m] for m in MODES], alpha=0.75)
for xi, pv in zip(x, param_vals):
    ax.text(xi, pv + 500, f"{pv:,}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(xlabels)
ax.set_ylabel("Total Trainable Parameters")
ax.set_title("Figure 3: Trainable Parameter Count per Sharing Mode")
ax.grid(axis="y", alpha=0.3)
save(fig, "fig3_param_count")

# ═══════════════════════════════════════════════════════════════════════════
# Figure 4 — Return variability (box + strip)
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 5))
data_by_mode = [df[df["Mode"] == m]["Test_Raw_Return"].values for m in MODES]
bplot = ax.boxplot(data_by_mode, positions=x, widths=BAR_W * 0.8,
                   patch_artist=True, medianprops=dict(color="black", linewidth=2))
for patch, mode in zip(bplot["boxes"], MODES):
    patch.set_facecolor(COLORS[mode]); patch.set_alpha(0.65)
for i, mode in enumerate(MODES):
    sub = df[df["Mode"] == mode]
    jitter = np.random.default_rng(0).uniform(-0.07, 0.07, len(sub))
    ax.scatter(i + jitter, sub["Test_Raw_Return"],
               color=COLORS[mode], edgecolors="black", s=60, zorder=5)
ax.set_xticks(x); ax.set_xticklabels(xlabels)
ax.set_ylabel("Test Raw Return")
ax.set_title("Figure 4: Return Variability Across Seeds by Sharing Mode")
ax.grid(axis="y", alpha=0.3)
save(fig, "fig4_return_variability")

# ═══════════════════════════════════════════════════════════════════════════
# Figure 5 — Pareto scatter: Compliance vs Return
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 5))
for i, row in df.iterrows():
    mode = row["Mode"]
    ax.scatter(row["Test_Compliance_Pct"], row["Test_Raw_Return"],
               color=COLORS[mode], marker=SEED_MARKERS[row["Seed"]],
               s=100, edgecolors="black", linewidth=0.6, zorder=5)
# legend: modes + seeds
mode_handles = [mpatches.Patch(color=COLORS[m], alpha=0.75,
                                label=MODE_LABELS[m]) for m in MODES]
seed_handles = [Line2D([0],[0], marker=SEED_MARKERS[s], color="gray",
                        linestyle="None", markersize=8,
                        label=f"seed {s}") for s in SEEDS]
ax.legend(handles=mode_handles + seed_handles, fontsize=8,
          loc="lower right", framealpha=0.85)
ax.set_xlabel("Governance Compliance (%)")
ax.set_ylabel("Test Raw Return (↑ better)")
ax.set_title("Figure 5: Pareto – Return vs. Compliance by Sharing Mode\n(upper-right quadrant preferred)")
ax.grid(alpha=0.25)
# annotate quadrant
ax.axvline(70, color="gray", linewidth=0.6, linestyle=":")
ax.axhline(-200, color="gray", linewidth=0.6, linestyle=":")
save(fig, "fig5_pareto")

# ═══════════════════════════════════════════════════════════════════════════
# Figure 6 — Per-seed table as heatmap
# ═══════════════════════════════════════════════════════════════════════════
# pivot: rows = mode, cols = seed
pivot_ret  = df.pivot(index="Mode", columns="Seed", values="Test_Raw_Return").reindex(MODES)
pivot_comp = df.pivot(index="Mode", columns="Seed", values="Test_Compliance_Pct").reindex(MODES)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for ax2, pivot, title, cmap, fmt in [
    (axes[0], pivot_ret,  "Test Raw Return (per seed)", "RdYlGn", "{:.1f}"),
    (axes[1], pivot_comp, "Compliance % (per seed)",   "RdYlGn", "{:.1f}%"),
]:
    im = ax2.imshow(pivot.values, cmap=cmap, aspect="auto",
                    vmin=pivot.values.min() * 1.05)
    ax2.set_xticks(range(len(SEEDS)))
    ax2.set_xticklabels([f"seed {s}" for s in pivot.columns], fontsize=9)
    ax2.set_yticks(range(len(MODES)))
    ax2.set_yticklabels([MODE_LABELS[m] for m in MODES], fontsize=9)
    ax2.set_title(title, fontsize=10)
    for r in range(len(MODES)):
        for c in range(len(SEEDS)):
            val = pivot.values[r, c]
            ax2.text(c, r, fmt.format(val), ha="center", va="center",
                     fontsize=9, color="black")
    fig.colorbar(im, ax=ax2, shrink=0.85)
fig.suptitle("Figure 6: Per-Seed Results (Return and Compliance)",
             fontsize=11, y=1.02)
plt.tight_layout()
save(fig, "fig6_per_seed_heatmap")

# ═══════════════════════════════════════════════════════════════════════════
# Figure 7 — Return / Compliance dual-axis summary bar
# ═══════════════════════════════════════════════════════════════════════════
fig, ax1 = plt.subplots(figsize=(8, 5))
ax2b = ax1.twinx()
bw   = 0.3
x1   = x - bw / 2
x2   = x + bw / 2
bars1 = ax1.bar(x1, agg["mean_return"], bw,
                color=[COLORS[m] for m in MODES], alpha=0.75,
                label="Mean Raw Return (left axis)")
bars2 = ax2b.bar(x2, agg["mean_comp"], bw,
                 color=[COLORS[m] for m in MODES], alpha=0.40,
                 hatch="//", label="Compliance % (right axis)")
ax1.set_ylabel("Mean Test Raw Return", color="steelblue")
ax2b.set_ylabel("Mean Governance Compliance (%)", color="darkorange")
ax1.set_xticks(x); ax1.set_xticklabels(xlabels)
ax1.set_title("Figure 7: Return vs. Compliance Summary (Dual Axis)")
h1 = mpatches.Patch(color="steelblue", alpha=0.75, label="Return (left)")
h2 = mpatches.Patch(color="darkorange", alpha=0.5, hatch="//", label="Compliance (right)")
ax1.legend(handles=[h1, h2], fontsize=9, loc="lower left")
ax1.grid(axis="y", alpha=0.3)
save(fig, "fig7_dual_axis_summary")

# ═══════════════════════════════════════════════════════════════════════════
# Print summary table for reference
# ═══════════════════════════════════════════════════════════════════════════
print("\n── Aggregate Summary ──────────────────────────────")
for mode in MODES:
    r = agg.loc[mode]
    print(f"{MODE_LABELS[mode]:25s}  Return {r.mean_return:8.2f} ± {r.std_return:6.2f}"
          f"  Compliance {r.mean_comp:5.1f}% ± {r.std_comp:4.1f}%"
          f"  Params {int(r.n_params):,}")

print(f"\nAll figures saved to: {OUT_DIR}/")
