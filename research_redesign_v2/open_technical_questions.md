# Technical Decisions Log (All Planning Questions Resolved)

**Status:** **All planning decisions resolved. Ready for explicit Stage 1 implementation approval.**

## Resolved Decisions (2026-12-23)

| # | Question | Locked Decision | Reflected In |
|---|---|---|---|
| 1 | Primary constraint budget | **`d = 0.03`** (`d = 0.01` as Stage 5 sensitivity experiment) | `pid_lagrangian_specification.md`, `cost_masking_specification.md`, `benchmark_comparison_matrix.md`, `experimental_protocol.md`, `implementation_plan.md` |
| 2 | Initial Lagrange multiplier | **`λ_0 = 0.0`** | `pid_lagrangian_specification.md`, `benchmark_comparison_matrix.md`, `experimental_protocol.md`, `implementation_plan.md` |
| 3 | Integral decay factor | **`ρ_I = 1.0`** (exact Stooke et al. 2020 clamped integral with anti-windup freeze at `λ_max`) | `pid_lagrangian_specification.md`, `benchmark_comparison_matrix.md`, `experimental_protocol.md`, `implementation_plan.md` |
| 4 | Legacy evaluator columns | **Preserve all legacy columns** (`adaptation_latency_steps`, `jains_fairness`) and **add** new columns (`revocation_window_violation_count`, `true_revocation_recovery_steps`, `applicable_violation_rate`, `discounted_masked_cost`, `cvar_09_violation_rate`, `violation_parity`, `coverage_parity`) | `experimental_protocol.md`, `implementation_plan.md` |
| 5 | Projected dual ascent timing | **Included in Stage 4** as an unconfounded 3-way controller ablation on identical `DGC-GGRL` architecture (`DGC-GGRL-Fixed`, `DGC-GGRL-DualAscent`, `DGC-GGRL-PID-L`) | `pid_lagrangian_specification.md`, `benchmark_comparison_matrix.md`, `experimental_protocol.md`, `implementation_plan.md` |
| 6 | Cost critic granularity | **Per-agent cost critic $\mathbf{V}^C(s_t) \in \mathbb{R}^N$** with centralized state input $s_t \in \mathbb{R}^{N(d_{\text{obs}}+4)}$ (matching $\mathbf{V}^R(s_t) \in \mathbb{R}^N$) | `cost_masking_specification.md`, `gradient_architecture_specification.md`, `benchmark_comparison_matrix.md`, `implementation_plan.md` |
| 7 | Stage 4 statistical role | **Screening only** (`n=5`, exact Wilcoxon floor `0.0625`). Use effect sizes ($d_z$), 95% CIs, seed consistency, and Pareto improvements. **Confirmatory claims reserved for Stage 5 (`n ≥ 10` seeds + power assessment).** | `experimental_protocol.md`, `implementation_plan.md` |
| 8 | $\text{CVaR}_{0.9}$ evaluation size | **`M ≥ 100` held-out test episodes/seed** (`TEST_SEEDS=[9101..9200]`), yielding `10` tail observations per seed, reported with per-seed values, mean/SD, and 95% CI (plus within-seed bootstrap CI). | `experimental_protocol.md`, `implementation_plan.md` |
| 9 | Variable-`N` critic | **Not required for zero-shot `N=8/10` inference** (uses only the shared actor). Retain a set-based pooled critic **only** if variable-`N` training/fine-tuning is planned. | `benchmark_comparison_matrix.md`, `experimental_protocol.md`, `implementation_plan.md` |
| 10 | Benchmark attribution | Explicitly distinguish frozen Option B fixed-penalty baselines from objective-matched PID-L models and controller ablations; never attribute cross-objective gains solely to graph design. | `benchmark_comparison_matrix.md`, `experimental_protocol.md`, `implementation_plan.md` |
| 11 | Stage 4 compute execution | **45 runs in two batches:** **Batch 4A** (`35` core runs: Models 1–7 × 5 seeds) + **Batch 4B** (`10` controller-ablation runs: `DGC-GGRL-Fixed` + `DGC-GGRL-DualAscent` × 5 seeds), identical seeds & conditions. | `benchmark_comparison_matrix.md`, `experimental_protocol.md`, `implementation_plan.md` |

## Remaining Open Questions

**None.** All technical and execution questions for Stages 0–5 are resolved. Awaiting explicit user approval to begin Stage 1.
