# Research Gap and Novelty Assessment

**Evaluation standard:** Do *not* claim novelty merely by combining existing components (GNN + PPO + Lagrangian + blockchain). A defensible contribution must solve a concrete, measurable failure mode that existing methods leave unresolved.

---

## 1. What Is Already Established in the Literature

1. **CTDE PPO & strong flat baselines (`MAPPO`, Yu et al. 2022):** Flat centralized-critic PPO is extremely competitive on small-team (`N=5`) cooperative tasks when given proper feature normalization and optimization hygiene.
2. **Constrained Markov Games (`MACPO`, `MAPPO-Lagrangian`, Gu et al. 2023; `P3O`, Zhang et al. 2022; `Scal-MAPPO-L`, Zhang et al. 2024):** Expected-cost constrained MARL with separate cost critics and Lagrange multipliers (or ReLU penalties) is mature for **static** safety costs.
3. **Multiplier stabilization (`PID Lagrangian`, Stooke et al. 2020):** Integral-only dual ascent oscillates; PID control reduces overshoot.
4. **Single-graph safe MARL (`GS-MARL`, Gou et al. 2026; `GCBF+`, Zhang et al. 2025):** Encoding spatial proximity via GNNs supports scalable collision avoidance and variable team sizes.
5. **Hard shielding (`Alshiekh et al. 2018`; `ElSayed-Aly et al. 2021`):** Preemptive/post-posed shields enforce hard per-step safety but mask whether the learned policy itself is compliant.
6. **Blockchain-MARL separation (Liu & Li 2022; Kim & Ibrahim 2023; Zhu et al. 2025):** Permissioned ledgers provide tamper-evident audit trails and BFT state consensus, distinct from gradient-based policy learning.

## 2. What Is Not Adequately Addressed

1. **Non-stationary, heterogeneous authorization constraints in cooperative MARL.** Almost all safe MARL benchmarks (Safe MA-MuJoCo, Safety Gym, GS-MARL Polygon/Line) apply **static, homogeneous** safety costs (e.g., collision or velocity limits) to every agent equally at every step. Real multi-agent governance requires **dynamic permission switching** (revocation, probation, conditional restoration) where *only a subset of agents* is constrained at any given timestep.
2. **Applicable-agent dilution and credit assignment under dynamic permissions.** Applying a team-averaged Lagrange multiplier (as in `MAPPO-Lagrangian` and our own `algorithms/constrained_rl.py`) mixes exempt (`FULL`) agents with constrained (`RESTRICTED`/`LIMITED`) agents, diluting cost gradients and delaying adaptation after step-9 revocation.
3. **Over-smoothing vs. representation decoupling in small/heterogeneous governance graphs.** Option B showed that GGRL's smoothed dual-GNN *hurt* compliance relative to `GNN-Gov` (`74.72%` vs `81.52%`) and `MAPPO-Gov` (`86.80%`), while *helping* task return vs `GNN-Gov` (`+26.25`) by keeping spatial representations cleaner. Existing safe graph-MARL papers do not analyze this tension when governance topology diverges from spatial topology.
4. **Evaluation protocol for dynamic governance switches.** Standard average return and average cost obscure *revocation-phase violation bursts*, *adaptation latency*, and *post-restoration recovery* (including rare worst-seed failures like Option B `GGRL` seed `123`: `9.6` viol/ep).

## 3. What Our Existing Implementation Already Contributes vs. What Must Be Newly Developed

| Already Implemented & Verified | Must Be Newly Developed for Redesign |
|---|---|
| `GovernanceSpreadEnv` with heterogeneous permissions, dynamic revocation/restoration schedule, feasible landmarks, and independent evaluator (`ExtendedGovernanceEvaluator`). | **Applicable-agent constraint mask** $m_{i,t} \in \{0,1\}$ and dynamic cost accounting separate from raw reward. |
| Temporal governance graph snapshot storage aligned per rollout timestep (`buffer.py`, `ggrl.py`). | **Dedicated Cost Critic(s)** + **decoupled actor/critic encoder gradients** (eliminating the `88.92 → 0.50` shared-encoder clipping distortion). |
| Separated L2 gradient clipping (`grad_utils.py`). | **Ego-governance skip/residual conditioning** + directed/edge-normalized governance message passing (fixing `PurePyTorchGCNConv` row-sum bug). |
| Local Ed25519 hash-chain audit logger (`audit_logger.py`) and separate standalone 4-validator PBFT benchmark. | **PID-Lagrangian dual updates** (conditioned on constrained agents / phases), optional **role/phase-aware constraint budgets** $d_{k,t}$, and optional **CVaR tail-risk ablation**. |
| Reproducible Option B 250k × 5-seed benchmark suite & stats pipeline. | **Fair constrained baselines** (`MAPPO-L`, `MAPPO-Gov-PID-L`, `GNN-Gov-PID-L`, fixed-penalty vs adaptive DGC-GGRL) + **zero-shot scalability / unexpected-revocation robustness tests**. |

## 4. Honest Novelty Verdict: **Incremental-to-Moderate** (Potentially Substantial *Only If* Empirically Proven)

- **If we merely add a scalar Lagrange multiplier to existing GGRL:** **Weak / incremental** — trivially superseded by `MAPPO-Lagrangian` (2023) and `GS-MARL` (2026).
- **If we build the complete, minimal DGC-GGRL formulation:** **Moderately novel and scientifically defensible**, resting on three falsifiable hypotheses:
  1. **H1 (Constraint-aware adaptation):** Separate cost critic + PID-Lagrangian with **applicable-agent masking** improves revocation-phase compliance and lowers adaptation latency compared to fixed-penalty reward shaping (`R_env - λ·c`) and unmasked team-level `MAPPO-L`.
  2. **H2 (Conditioned dual-graph representation):** Adding an **ego-governance skip connection** and decoupling critic/actor encoder gradients removes the `GGRL < GNN-Gov < MAPPO-Gov` compliance gap while retaining GGRL's lower critic loss / higher return vs `GNN-Gov`.
  3. **H3 (Out-of-distribution governance generalization):** Because relational graph encodings are permutation-equivariant and permission-conditioned, DGC-GGRL should generalize better than flat `MAPPO-Gov` when **team size `N` changes** or **unexpected (unscheduled) agents are revoked** — a regime where flat fixed-size concatenation cannot even run without retraining.

**Critical scientific honesty note:** On fixed `N=5` with known schedule, **flat `MAPPO-Gov` with PID-Lagrangian may remain competitive with or beat DGC-GGRL**. The manuscript must report that honestly and establish *where* relational governance graphs genuinely pay off (e.g., scalability, unseen revocations, heterogeneous role transfer), rather than assuming victory at `N=5`.
