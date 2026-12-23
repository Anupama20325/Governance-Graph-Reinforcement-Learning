# DGC-GGRL Approval-Ready Implementation Plan (Gated)

**Status:** **PLANNING ONLY — Awaiting Explicit Approval. Do NOT execute Stage 1.**  
**Branch:** `ggrl-redesign-v2` (from `option-b-remediation-benchmark`, commit `8122e7c89afca5bfb96bd169f853886bce3d255e`)  
**Manuscript Title (Preserved):** *"Policy-Aware Multi-Agent Reinforcement Learning with Graph-Based Interaction and Blockchain-Enabled Governance"*  
**Central Research Contribution:** **Agent-specific constraint adaptation under dynamic, heterogeneous authorization changes in cooperative multi-agent reinforcement learning.**

### Supporting Specifications
- [pid_lagrangian_specification.md](file:///Users/lt611-21/Governance-Graph-Reinforcement-Learning/research_redesign_v2/pid_lagrangian_specification.md)
- [cost_masking_specification.md](file:///Users/lt611-21/Governance-Graph-Reinforcement-Learning/research_redesign_v2/cost_masking_specification.md)
- [gradient_architecture_specification.md](file:///Users/lt611-21/Governance-Graph-Reinforcement-Learning/research_redesign_v2/gradient_architecture_specification.md)
- [benchmark_comparison_matrix.md](file:///Users/lt611-21/Governance-Graph-Reinforcement-Learning/research_redesign_v2/benchmark_comparison_matrix.md)
- [experimental_protocol.md](file:///Users/lt611-21/Governance-Graph-Reinforcement-Learning/research_redesign_v2/experimental_protocol.md)
- [open_technical_questions.md](file:///Users/lt611-21/Governance-Graph-Reinforcement-Learning/research_redesign_v2/open_technical_questions.md)

---

## Research Gaps Addressed
1. **Non-stationary, heterogeneous authorization constraints** in cooperative MARL (revocation, reputation drift, probation, conditional restoration).
2. **Applicable-agent dilution and credit assignment** under dynamic permissions (`FULL` vs. `RESTRICTED`/`LIMITED`).
3. **Over-smoothing vs. representation decoupling** in small/heterogeneous governance graphs (`N=5` Option B finding).
4. **Evaluation protocols for dynamic governance switches** (phase-specific, true recovery time, tail-risk $\text{CVaR}_{0.9}$, separated scaling vs. generalization).

---

## Gated Stages (Stage 0 → Stage 5)

### Stage 0 — Freeze and Verify Baseline *(Read-Only)*
- **Objective:** Confirm baseline repository state, branch isolation, and preservation of all historical results before any edit.
- **Required changes:** None (**strictly read-only**).
- **Tests / checks:** Verify `git branch` is `ggrl-redesign-v2`, commit `8122e7c` recorded, `results_option_b/full_250k/` intact (`30/30` runs, `180/180` checkpoints), `access.tex` and `results_phase3/` untouched.
- **Expected outputs:** Baseline verification log (already recorded in this planning package).
- **Acceptance criteria:** Zero modifications to existing code, results, or manuscript.
- **Failure conditions:** Any accidental mutation to frozen files or Option B outputs.
- **Decision gate:** **User approves Stage 1 + answers `open_technical_questions.md`.**

### Stage 1 — Core Algorithmic Modules
- **Objective:** Implement the minimal DGC-GGRL modules and matched PID-L baselines **without altering existing Option B model files**.
- **Required changes:**
  1. `models/gnn_encoders.py`: add `DirectedGraphConv` (per `cost_masking_specification.md §3`); leave `PurePyTorchGCNConv` untouched.
  2. `models/graph_fusion.py`: add `ResidualGovernanceFusion` (`[h_l || h_g || phi_ego]`).
  3. `algorithms/pid_lagrangian.py`: implement `PIDLagrangianController` (anti-windup, leaky decay option, smoothed positive derivative, full state serialization).
  4. `algorithms/buffer.py`: add optional `applicable_masks_storage` and `require_gov_snapshots=True` guard (raise `ValueError` on missing snapshot during update).
  5. `algorithms/dgc_ggrl.py`: implement `DGCGGRL` (new file; `algorithms/ggrl.py` untouched) with decoupled `V^R` and `V^C`, ego-gov skip, `DirectedGraphConv`, optional `share_actors`.
  6. `algorithms/mappo_gov_pidl.py` & `algorithms/gnn_gov_pidl.py`: matched PID-L baselines with identical controller, masking, and decoupled critics.
  7. `governance/governance_evaluator_extended.py`: add **new** metrics alongside existing ones (`applicable_violation_rate`, `true_revocation_recovery_steps`, `cvar_09_violation_rate`, `violation_parity`, `coverage_parity`) without silently renaming legacy columns.
- **Expected outputs:** Clean, minimal, backward-compatible modules on `ggrl-redesign-v2`.
- **Acceptance criteria:** All existing Option B checkpoints still load; `git diff` touches no historical results or `access.tex`.
- **Failure conditions:** Breaking Option B imports/checkpoints or silently modifying `algorithms/ggrl.py`.
- **Decision gate:** Code compiles and passes Stage 2 tests.

### Stage 2 — Unit and Regression Tests
- **Objective:** Mathematically verify every new mechanism via automated tests *before* any training run.
- **Required tests:**
  1. Asymmetric 3-node `DirectedGraphConv` test (`[[5.5], [40.0], [100.0]]`, `atol=1e-4`).
  2. Applicable-agent mask & zero double-masking test (1 `FULL`, 2 `RESTRICTED`, verifying `0.2513` numerical example).
  3. `PIDLagrangianController` tests: error sign, anti-windup freeze at `lambda_max`, `D_t=0` on cost decrease, exact checkpoint round-trip bit equality.
  4. Gradient-flow tests (actual `.grad` assertions): `V^R` and `V^C` losses produce **`None`/`0` grad on all actor GNN params**; actor loss produces finite non-zero grad on all branches; strictly disjoint optimizers; no `retain_graph=True`.
  5. Missing governance-graph snapshot raises `ValueError` during PPO update.
  6. Existing non-socket regression tests remain green (`69/69+`).
- **Expected outputs:** Test suite pass log.
- **Acceptance criteria:** **100% pass** on all new tests and existing non-socket tests.
- **Failure conditions:** Any gradient leakage, masking mismatch, non-determinism on checkpoint resume, or broken Option B regression test.
- **Decision gate:** Proceed to Stage 3 only after 100% test pass.

### Stage 3 — Short Sanity Run (`2,500` steps, seed `42`)
- **Objective:** Smoke-test the full training/validation/test/checkpoint pipeline across all 7 frozen models.
- **Required experiments:** `7` models × `1` seed (`42`) × `2,500` timesteps (`100` episodes) into `results_redesign_v2/sanity/`.
- **Expected outputs:** `*_train.csv`, `*_eval.csv`, `test_results_summary.csv`, checkpoints, gradient-norm and `lambda_t` diagnostics.
- **Acceptance criteria:** Zero crashes, zero post-episode-3 NaNs/Infs, finite `lambda_t ∈ [0, lambda_max]`, actor encoder gradient norms no longer crushed by critic gradients, valid checkpoint resume test (run 1,250 → save → resume → 2,500), and all new evaluator metrics populated.
- **Failure conditions:** Numerical divergence, `lambda` stuck at `lambda_max` trivially, missing/corrupt CSV columns, or resume mismatch.
- **Decision gate:** **Hard gate — Stage 4 MUST NOT proceed unless Stage 3 passes and user reviews sanity logs.**

### Stage 4 — Screening Benchmark (`250k` × 5 Matched Seeds, Two Batches)
- **Objective:** Fairly evaluate the 7 frozen models **plus the unconfounded 3-way controller ablation on `DGC-GGRL`** (`results_redesign_v2/screen_250k/`).
- **Locked settings:** `d = 0.03` primary (`d = 0.01` sensitivity in Stage 5), `λ_0 = 0.0`, `ρ_I = 1.0`, per-agent `V^R(s), V^C(s) ∈ R^N` with centralized state input `s_t ∈ R^{N(d_obs+4)}`, **`TEST_SEEDS=[9101..9200]` (`100` deterministic episodes/seed for stable $\text{CVaR}_{0.9}$)**.
- **Two-batch compute execution (45 runs total, identical seeds & conditions):**
  - **Batch 4A (35 core runs):** Models 1–7 × `5` seeds `[42, 123, 2026, 7, 21]` × `250k` steps.
  - **Batch 4B (10 controller-ablation runs):** `DGC-GGRL-Fixed` (5 seeds) + `DGC-GGRL-DualAscent` (5 seeds) on the **exact same `DGC-GGRL` architecture** (identical seeds, env, and evaluation splits).
- **Attribution rule:** Distinguish frozen Option B baselines (`MAPPO`, `MAPPO-Gov`, `GNN-MARL`, `GGRL`) from matched PID-L models (`MAPPO-Gov-PID-L`, `GNN-Gov-PID-L`, `DGC-GGRL-PID-L`) and controller ablations. **Never** attribute improvements solely to graph design using comparisons that also change the training objective.
- **Expected outputs:** Per-seed & aggregate CSVs, phase-specific tables, legacy + new evaluator columns, per-seed $\text{CVaR}_{0.9}$ (10 worst of 100 test ep/seed) + mean/SD/CI, effect sizes ($d_z$), 95% CIs, Pareto plots, `lambda_t` & gradient-norm plots.
- **Acceptance criteria (screening gate — NOT confirmatory significance):**
  - *Note:* With `n = 5` matched seed pairs, the minimum two-sided exact Wilcoxon p-value is **`0.0625`**. Stage 4 is strictly for screening using **effect sizes ($d_z$), 95% confidence intervals, consistency across seeds, and return–compliance Pareto improvements**.
  - Proceed to Stage 5 if `DGC-GGRL-PID-L` clearly closes Option B's compliance gap vs `GGRL` **AND** shows a consistent directional/effect-size or Pareto edge on at least one primary axis (revocation adaptation, $\text{CVaR}_{0.9}$ tail risk, or return–compliance trade-off) against objective-matched `MAPPO-Gov-PID-L` or `GNN-Gov-PID-L`.
- **Failure conditions:** `DGC-GGRL-PID-L` trails both `MAPPO-Gov-PID-L` and `GNN-Gov-PID-L` across return, compliance, and tail risk.
- **Decision gate:** **Hard gate — Stage 5 MUST NOT proceed unless Stage 4 demonstrates a meaningful research signal.** Otherwise pivot manuscript claims honestly to the empirical benchmark findings.

### Stage 5 — Final Publication Evidence (Confirmatory)
- **Objective:** Establish confirmatory statistical power, scaling, generalization, and single-factor ablations.
- **Required experiments:**
  - **`n ≥ 10` matched seeds** for top 3–4 methods with an explicit statistical power assessment.
  - Sensitivity experiment at **`d = 0.01`**.
  - Single-factor architectural ablations (`A1` ego-gov skip, `A2` `DirectedGraphConv` vs `PurePyTorchGCNConv`, `A3` critic decoupling vs shared-encoder grads, `A4` applicable-agent masking vs unmasked team denominator).
  - Separated **Scaling (`N=5 → N=8, N=10`, `share_actors=True` — zero-shot inference requires only the shared actor; set-based pooled critic retained only if variable-`N` training/fine-tuning is planned)** and **Generalization (`GEN_SEEDS=[9301..9320]`: C1–C3 schedules, D1 `agent_0` unseen identity, D2 dual revocation, E random unexpected revocation)** suites.
  - Optional CVaR ($\alpha=0.9$) and optional preemptive action shield (separate table).
  - Keep standalone 4-validator PBFT benchmark separate from MARL policy results.
- **Acceptance criteria:** Holm-Bonferroni corrected confirmatory evidence (with `n ≥ 10` seeds) or honest scoped negative/trade-off findings; complete reproducibility bundle.
- **Decision gate:** User approval to revise `access.tex`.
