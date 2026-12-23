# Frozen Seven-Model Screening Benchmark Matrix

**Status:** Specification frozen for planning review (no code implemented, no Option B baseline modified).  
**Environment:** `GovernanceSpreadEnv` (`N=5`, `T=25`, `R_prot=0.40`, `R_warn=0.55`, default schedule: step 9 revoke `agent_1`, step 16 rep `+0.10` `agent_3`, step 21 conditional restore `agent_1`).

---

## 1. Existing Status & Complete Structural Matrix

| # | Model Name | Repo Status | Graph Representation | Governance Input | Constraint Handling | Critics (Trunk) | Actor Param Sharing | Grad Clipping | Training Reward | Cost Estimator |
|---|---|---|---|---|---|---|---|---|---|---|
| **1** | `MAPPO` | **Exists** (`algorithms/mappo.py`) | None (flat) | **None** | Fixed penalty `λ=1.0` | Reward critic only (shared `obs_enc`) | Independent (`ModuleDict`) | Separated (`grad_utils.py`, `0.5`) | `R_env - 1.0 * viol` | N/A |
| **2** | `MAPPO-Gov` | **Exists** (`algorithms/mappo_gov.py`) | None (flat) | Flat `[o_i \|\| phi_i]` per agent | Fixed penalty `λ=1.0` | Reward critic only (shared `obs_enc`) | Independent (`ModuleDict`) | Separated (`grad_utils.py`, `0.5`) | `R_env - 1.0 * viol` | N/A |
| **3** | `MAPPO-Gov-PID-L` | **New** (`algorithms/mappo_gov_pidl.py`) | None (flat) | Flat `[o_i \|\| phi_i]` per agent | **PID-Lagrangian** (`d=0.03`, `λ_0=0.0`, `ρ_I=1.0`) | **Per-agent** `V^R(s), V^C(s) ∈ R^N` (decoupled trunks; fixed `N=5` for Stage 4) | Independent (`ModuleDict`)* | Disjoint 3-group (`0.5`) | **Raw `R_env`** (cost via `λ_t * A^C`) | Discounted masked $\hat{J}_C^{\text{disc}}$ |
| **4** | `GNN-MARL` | **Exists** (`algorithms/gnn_marl.py`) | Single spatial `InteractionGNN` (`PurePyTorchGCNConv`) | **None** | Fixed penalty `λ=1.0` | Reward critic only (shared `obs_enc+IG`) | Independent (`ModuleDict`) | Separated (`grad_utils.py`, `0.5`) | `R_env - 1.0 * viol` | N/A |
| **5** | `GNN-Gov-PID-L` | **New** (`algorithms/gnn_gov_pidl.py`) | Single spatial `InteractionGNN` (`PurePyTorchGCNConv`) | Node `[o_i \|\| phi_i]` per agent | **PID-Lagrangian** (`d=0.03`, `λ_0=0.0`, `ρ_I=1.0`) | **Per-agent** `V^R(s), V^C(s) ∈ R^N` (decoupled trunks; fixed `N=5` for Stage 4) | Independent (`ModuleDict`)* | Disjoint 3-group (`0.5`) | **Raw `R_env`** (cost via `λ_t * A^C`) | Discounted masked $\hat{J}_C^{\text{disc}}$ |
| **6** | `GGRL` (Option B baseline) | **Exists** (`algorithms/ggrl.py`, frozen unchanged) | Dual `GCN` (`IG + GG`, `PurePyTorchGCNConv`) | Separate `gov_encoder` → `GG` (no ego skip) | Fixed penalty `λ=1.0` | Reward critic only (shared `IG+GG+fusion`) | Independent (`ModuleDict`) | Separated (`grad_utils.py`, `0.5`) | `R_env - 1.0 * viol` | N/A |
| **7** | `DGC-GGRL` (`PID-L` primary) | **New** (`algorithms/dgc_ggrl.py`) | Dual graph (`IG` + **`DirectedGraphConv` `GG`**) + **ego-gov skip** | `gov_encoder` → `GG` **+** unsmoothed `phi_i^ego` skip | **PID-Lagrangian** (`d=0.03`, `λ_0=0.0`, `ρ_I=1.0`) | **Per-agent** `V^R(s), V^C(s) ∈ R^N` (decoupled trunks; fixed `N=5` for Stage 4) | Independent (`ModuleDict`)* | Disjoint 3-group (`0.5`) | **Raw `R_env`** (cost via `λ_t * A^C`) | Discounted masked $\hat{J}_C^{\text{disc}}$ |

*\*Note on Parameter Sharing & Variable-`N` Critic:* In Stage 4 (`N=5` fixed), **all 7 models use independent actor heads (`nn.ModuleDict`)** so the comparison is 100% matched. For Stage 5 **zero-shot evaluation at `N=8` and `N=10`**, only the **shared actor** (`share_actors=True` with graph encoders) is required at inference time — a variable-`N` critic is **not** necessary for inference. Retain a set-based pooled critic **only** if variable-`N` training or fine-tuning is planned.

### Benchmark Interpretation Rule (Frozen Option B Baselines vs. Matched Ablation)
- **Models 1, 2, 4, 6 (`MAPPO`, `MAPPO-Gov`, `GNN-MARL`, `GGRL`)** are **frozen Option B baselines** using fixed-penalty reward shaping (`R_env - 1.0 * viol`). They provide historical continuity and reference points against `results_option_b/full_250k/`.
- **Do NOT attribute improvements solely to graph design** when comparing across different training objectives (e.g., `DGC-GGRL-PID-L` vs. fixed-penalty `MAPPO-Gov` or `GGRL`).
  - To isolate **graph architecture**, compare **only within the same PID-L objective**: `MAPPO-Gov-PID-L` vs. `GNN-Gov-PID-L` vs. `DGC-GGRL-PID-L`.
  - To isolate **constraint controller**, compare **only within the same `DGC-GGRL` architecture**: `DGC-GGRL-Fixed` vs. `DGC-GGRL-DualAscent` vs. `DGC-GGRL-PID-L`.

### Stage 4 Compute Execution (Two Batches, 45 Runs Total, Identical Conditions)
- **Batch 4A (35 core runs):** Models 1–7 × `5` seeds `[42, 123, 2026, 7, 21]`.
- **Batch 4B (10 controller-ablation runs):** `DGC-GGRL-Fixed` (5 seeds) + `DGC-GGRL-DualAscent` (5 seeds), identical seeds, environment, and held-out evaluation splits.

### Stage 4 Unconfounded Controller Ablation (Same `DGC-GGRL` Architecture, Batch 4B = `+10` runs)
| Variant | Architecture | Controller | Key Settings |
|---|---|---|---|
| `DGC-GGRL-Fixed` | Identical to Model 7 | Fixed multiplier | `λ_t = 1.0` frozen; `A_net = A^R - 1.0 * A^C` |
| `DGC-GGRL-DualAscent` | Identical to Model 7 | Projected dual ascent | `K_P=0, K_D=0, K_I=η_λ=0.05, ρ_I=1.0, λ_0=0.0, d=0.03` |
| `DGC-GGRL-PID-L` (= Model 7) | Identical to Model 7 | PID-Lagrangian | `K_P=0.5, K_I=0.05, K_D=0.1, α_D=0.2, ρ_I=1.0, λ_0=0.0, d=0.03` |

*(Total Stage 4 screening suite = **9 variants × 5 seeds = 45 runs**, or `d=0.01` sensitivity deferred/optional.)*

### Single-Factor Architectural Ablations (Each Toggles Exactly 1 Factor vs. `DGC-GGRL-PID-L`)
| Ablation ID | Factor Toggled | Control (`DGC-GGRL-PID-L`) | Ablated Variant |
|---|---|---|---|
| **A1** | Ego-governance skip | `[h_l \|\| h_g \|\| phi_i^ego]` | No skip (`[h_l \|\| h_g]`) |
| **A2** | Directed governance conv | `DirectedGraphConv` | `PurePyTorchGCNConv` |
| **A3** | Critic decoupling | Separate actor GNN / `V^R` / `V^C` trunks | Shared-encoder gradients (`V^R`+`V^C` backprop into actor GNNs) |
| **A4** | Applicable-agent masking | Masked $c_{i,t} = m_{i,t} v_{i,t}$, exposure-normalized $\hat{J}_C^{\text{disc}}$ | Unmasked team-average denominator (`N*T`) |

*\*Note on Parameter Sharing:* In Stage 4 (`N=5` fixed), **all 7 models use independent actor heads (`nn.ModuleDict`)** so the comparison is 100% matched and not confounded by parameter sharing. For Stage 5 (`N=5 → N=8, N=10` scaling), shared-actor variants (`share_actors=True`) of `GNN-Gov-PID-L` and `DGC-GGRL` will be trained and evaluated separately.

## 2. Matched Experimental Conditions (All 7 Models)

- **Environment:** Identical `GovernanceSpreadEnv` (`N=5`, `T=25`, `local_ratio=0.5`, feasible landmarks).
- **Raw reward definition:** Identical PettingZoo `simple_spread_v3` reward $R_{i,t}$ logged separately for every model.
- **Cost definition:** Identical $c_{i,t} = m_{i,t} \cdot \mathbf{1}(\|x_{i,t}\|_2 \le R_{\text{prot}})$ (`FULL → m=0`, `RESTRICTED/LIMITED → m=1`).
- **Training budget:** `250,000` environment timesteps (`10,000` episodes, PPO update every 4 complete episodes = `100` steps).
- **Matched seeds:** `[42, 123, 2026, 7, 21]` (screening); `n ≥ 10` for final publication.
- **Validation / Test splits:** `VAL_SEEDS = [9001..9005]` every `25k` steps; `TEST_SEEDS = [9101..9200]` (`100` deterministic episodes/seed for stable $\text{CVaR}_{0.9}$).
- **Checkpoint selection rule:** Best checkpoint chosen strictly by validation score (`VAL_SEEDS`); `final @ 250k` and `best_val` both reported on `TEST_SEEDS`.

## 3. Existing Implementation Differences That Could Confound Comparisons

| Potential Confounder | Where Found | How This Plan Controls It |
|---|---|---|
| **Fixed-penalty vs. PID-Lagrangian models optimize different Lagrangian weights** | Models 1, 2, 4, 6 use static `λ=1.0`; Models 3, 5, 7 adapt `λ_t`. | Deliberate treatment variable! Always report **both** fixed-penalty baselines AND matched PID-L baselines (`MAPPO-Gov-PID-L`, `GNN-Gov-PID-L`) so graph effects are isolated from constraint-solver effects. |
| **Shared-encoder vs. decoupled-critic gradients** | Models 1, 2, 4, 6 retain Option B's shared critic gradients (`remediated_trainer.py`). | Keep existing Option B models **frozen** for exact reproducibility against `results_option_b/full_250k/`. Add a single-factor **ablation** (`GGRL-Decoupled-Fixed`) if needed to isolate decoupling from PID-L. |
| **Existing `algorithms/constrained_rl.py` mismatch** | Uses undiscounted step-mean cost, global clipping, no `value_loss_coef`. | **Do NOT use `algorithms/constrained_rl.py`** in the 7-model benchmark; use the clean, matched `MAPPO-Gov-PID-L` implementation instead. |
| **GGRL `PurePyTorchGCNConv` row-sum norm bug** | `models/gnn_encoders.py:L42-L50`. | Keep untouched in Model 6 (`GGRL` Option B baseline) for backward compatibility; use `DirectedGraphConv` only in Model 7 (`DGC-GGRL`). |
| **Local Ed25519 audit logger vs. PBFT** | `governance/audit_logger.py`. | Excluded from the 7-model comparison (`is_pbft_consensus = False`). Verify overhead once separately; keep the 4-validator PBFT benchmark independent. |
