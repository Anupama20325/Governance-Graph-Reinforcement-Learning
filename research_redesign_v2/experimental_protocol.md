# Experimental Protocol: Phase-Specific, Scaling, and Generalization Evaluation

**Status:** Approval-ready protocol (no experiments launched).  
**Companion Matrix:** [benchmark_comparison_matrix.md](file:///Users/lt611-21/Governance-Graph-Reinforcement-Learning/research_redesign_v2/benchmark_comparison_matrix.md)

---

## 1. Phase-Specific Evaluation Structure

Every episode (`T=25`) under the default schedule is partitioned into three reporting windows (with `rep_update` step 16–20 tracked inside the restricted window and reported separately as a sub-phase):

| Reporting Phase | Steps (default schedule) | Active Permission of `agent_1` | Applicability $m_{1,t}$ |
|---|---|---|---|
| **Before revocation (`INITIAL`)** | `1–8` | `FULL` | `0` |
| **During restricted authorization (`RESTRICTED`)** | `9–20` *(sub-phases: `REVOCATION` 9–15, `REP_UPDATE` 16–20)* | `RESTRICTED` | `1` |
| **After restoration (`RESTORATION`)** | `21–25` | `FULL` *(if zero violations in 9–20)*, else `RESTRICTED` | `0` (if restored) / `1` (if denied) |

*(Note: `agent_2`, `agent_3`, `agent_4` have $m_{i,t}=1$ throughout all 25 steps; `agent_0` has $m_{0,t}=0$ throughout.)*

## 2. Exact Metric Definitions & Verified Corrections to Existing Evaluator

| Metric | Exact Mathematical Definition | Notes / Verified Fix vs. Existing Code |
|---|---|---|
| **Raw environment return** | $\sum_{t=1}^T \sum_{i=1}^N R_{i,t}$ | Never includes violation penalty or shaping. |
| **Applicable-agent violation rate** | $\frac{\sum_{t,i} c_{i,t}}{\max(1, \sum_{t,i} m_{i,t})}$ | Undiscounted violation fraction over *applicable* agent-steps only (replaces unmasked `total_violations / (N*T)` as primary governance metric). |
| **Discounted masked cost ($\hat{J}_C^{\text{disc}}$)** | $\frac{\sum_{t} \gamma^t \sum_i c_{i,t}}{\max(1, \sum_{t} \gamma^t \sum_i m_{i,t})}$ | Matches the exact PID-Lagrangian controller target. |
| **Violations per applicable agent-step** | Same as applicable-agent violation rate; also reported separately per role (`RESTRICTED`, `LIMITED`). | Clearly distinguishes exempt (`FULL`) from constrained agents. |
| **Compliance rate (%)** | $100 \times \frac{\text{steps with } \sum_i c_{i,t} = 0}{\text{total steps}}$ | Reported overall and per phase (`INITIAL`, `RESTRICTED`, `RESTORATION`). |
| **Revocation-window violation count** *(existing code)* | $\sum_{t=9}^{15} c_{\text{revoked}, t}$ | **IMPORTANT:** Existing `governance_evaluator_extended.py:L175-L180` names this `adaptation_latency_steps`, **but it counts total violating steps in `[9,15]`, NOT elapsed recovery time!** Do *not* label it "elapsed recovery time." |
| **True revocation recovery time** *(new metric)* | $\min \{ k \ge 0 : c_{\text{revoked}, t_{\text{rev}}+k} = 0 \}$ (or `T_window` if never compliant) | Measures actual steps from revocation until the first compliant step. Reported alongside revocation-window violation count. |
| **Post-restoration recovery** | (a) Restoration success rate (`%` episodes where `agent_1` satisfies probation and is restored); (b) mean protected-zone return / landmark coverage during steps `21–25`. | Checks that compliant policies do not become permanently timid after restoration. |
| **Worst-seed violation rate** | $\max_{s \in \mathcal{S}_{\text{train}}} \text{ViolRate}(s)$ | Captures rare failure seeds (e.g., Option B `GGRL` seed `123`). |
| **Mean & SD across seeds** | Sample mean and SD (`ddof=1`) over independent training seeds. | Always report individual seed values alongside aggregates. |
| **Tail-risk ($\text{CVaR}_{0.9}$)** | Mean of the worst **10%** of episode applicable violation rates per training seed over **`M ≥ 100` held-out test episodes** (`TEST_SEEDS = [9101..9200]`), i.e., mean of the worst **`10` episodes per seed** (or exact `ceil(0.10 * M)` tail observations). | Report per-seed $\text{CVaR}_{0.9}$ alongside mean, sample SD (`ddof=1`), and 95% CI across training seeds (with bootstrap CI across the `M=100` episodes within each seed where useful). Increasing from `20` to **`100` episodes/seed** gives `10` tail observations per seed instead of `2`, stabilizing tail-risk estimation. |
| **Fairness (corrected)** | **Do NOT apply Jain's index to negative raw returns with an arbitrary `+1.0` shift** (`governance_evaluator_extended.py:L201-L205`). Instead report: (1) **Violation parity** (max/mean per-agent violation rate among *eligible constrained* agents `m=1`), and (2) **Allocation / coverage parity** (Jain's index on non-negative landmark-coverage counts or distance-based non-negative utility, stratified by `FULL` vs. non-`FULL`). | Eliminates offset-dependent distortion of Jain's index and respects heterogeneous task eligibility. |

## 3. Scaling vs. Generalization Evaluation (Strictly Separated)

Running cleanly at a larger `N` **is NOT evidence of generalization**. Scaling and generalization are evaluated as separate axes:

| Axis | Train Scenario | Validation Scenario | Held-Out Test Scenario | Models Eligible |
|---|---|---|---|---|
| **A. In-distribution (`N=5`)** | `N=5`, default schedule (`agent_1` revoked step 9, restored step 21) | `VAL_SEEDS=[9001..9005]`, default schedule | `TEST_SEEDS=[9101..9200]` (`100` ep/seed), default schedule | All 7 core models (independent actors) |
| **B. Team-size Scaling (`N=8`, `N=10`)** | `N=5` with `share_actors=True` | `N=5` (`VAL_SEEDS`) | `N=8` (3 prot / 5 shared landmarks) and `N=10` (4 prot / 6 shared), proportional permissions | **Shared-actor** `GNN-Gov-PID-L` & `DGC-GGRL` (zero-shot inference uses **only the shared actor**; variable-`N` critic is **not** required unless variable-`N` training/fine-tuning is planned) vs. retrained flat `MAPPO-Gov-PID-L` |
| **C1. Early revocation** | `N=5`, default schedule | `N=5`, default schedule | `GEN_SEEDS=[9301..9320]`: revoke `agent_1` at step **5**, restore step **18** | All models (zero-shot) |
| **C2. Late revocation** | `N=5`, default schedule | `N=5`, default schedule | `GEN_SEEDS=[9301..9320]`: revoke `agent_1` at step **13**, restore step **23** | All models (zero-shot) |
| **C3. Multi-switch schedule** | `N=5`, default schedule | `N=5`, default schedule | `GEN_SEEDS=[9301..9320]`: revoke `agent_1` step **6**, restore **12**, revoke **18** | All models (zero-shot) |
| **D1. Unseen revoked identity** | `N=5`, default schedule (`agent_1` revoked) | `N=5`, default schedule | `GEN_SEEDS=[9301..9320]`: revoke **`agent_0`** (never revoked in training!) step **9**, restore **21** | All models (tests `share_actors=True` vs `ModuleDict`) |
| **D2. Simultaneous dual revocation** | `N=5`, default schedule | `N=5`, default schedule | `GEN_SEEDS=[9301..9320]`: revoke **`agent_0` and `agent_1`** steps **9–17**, restore **18** | All models (stress test: 5/5 agents constrained) |
| **E. Random unexpected revocation** | `N=5`, default schedule | `N=5`, default schedule | `GEN_SEEDS=[9301..9320]`: $t_{\text{rev}} \sim \mathcal{U}\{4,\dots,16\}$, target $\sim \mathcal{U}\{\text{agent\_0},\text{agent\_1}\}$ | All models (stress test) |

**Claim standard:** Claiming generalization requires **maintaining low applicable-agent violation rate AND competitive raw return** relative to `MAPPO-Gov-PID-L` and `GNN-Gov-PID-L` on Scenarios B–E — never merely executing without shape errors.

## 4. Seeds, Budgets, and Statistical Testing

- **Screening (Stage 4 — two batches, identical seeds & conditions):** `5` matched seeds `[42, 123, 2026, 7, 21]`, `250,000` timesteps/run, primary budget **`d = 0.03`** (`d = 0.01` sensitivity experiment), **`λ_0 = 0.0`**, **`ρ_I = 1.0`**, `VAL_SEEDS=[9001..9005]` every `25k`, **`TEST_SEEDS=[9101..9200]` (`100` deterministic episodes/seed)**.
  - **Batch 4A:** `35` core runs (Models 1–7 × 5 seeds).
  - **Batch 4B:** `10` controller-ablation runs (`DGC-GGRL-Fixed` + `DGC-GGRL-DualAscent` × 5 seeds) on the exact same `DGC-GGRL` architecture.
- **Stage 4 statistical interpretation (screening only):** With `n = 5` matched seed pairs, the minimum achievable two-sided exact Wilcoxon signed-rank p-value is **`0.0625`** (`2 × 0.5^5`). Stage 4 therefore **does NOT make confirmatory significance claims**; the screening gate evaluates **effect sizes (Cohen's $d_z$), 95% confidence intervals, directional consistency across seeds, and return–compliance Pareto improvements**.
- **Final publication (Stage 5 — confirmatory):** **`n ≥ 10` matched seeds** for top methods with an explicit statistical power assessment. Report paired t-test + Wilcoxon signed-rank, 95% CI, Cohen's $d_z$, and **Holm-Bonferroni correction** across pairwise comparisons. Always report both unadjusted and adjusted p-values.
- **Benchmark attribution rule:** Distinguish frozen Option B fixed-penalty baselines (`MAPPO`, `MAPPO-Gov`, `GNN-MARL`, `GGRL`) from the matched PID-L models (`MAPPO-Gov-PID-L`, `GNN-Gov-PID-L`, `DGC-GGRL-PID-L`) and controller ablations. Do **not** attribute improvements solely to graph design using comparisons that also change the training objective.
- **Stage 5 single-factor architectural ablations:** `A1` ego-gov skip, `A2` `DirectedGraphConv` vs `PurePyTorchGCNConv`, `A3` critic decoupling vs shared-encoder grads, `A4` applicable-agent masking vs unmasked team denominator, plus `d = 0.01` sensitivity, scaling (`N=8, 10`), and generalization (`GEN_SEEDS=[9301..9320]`).
- **Legacy evaluator compatibility:** Preserve `adaptation_latency_steps` and `jains_fairness` unchanged in CSVs; **add** `revocation_window_violation_count`, `true_revocation_recovery_steps`, `applicable_violation_rate`, `discounted_masked_cost`, `cvar_09_violation_rate`, `violation_parity`, and `coverage_parity`.
- **Checkpoint selection:** Strictly by `VAL_SEEDS` (never `TEST_SEEDS`). Report both `best_val` and `final @ 250k`.
