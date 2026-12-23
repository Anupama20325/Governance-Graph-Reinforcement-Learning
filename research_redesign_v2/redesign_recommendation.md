# Redesign Recommendation: GGRL v2

**Date:** 2026-12-23  
**Branch:** `ggrl-redesign-v2` (base commit `8122e7c89afca5bfb96bd169f853886bce3d255e`)  
**Decision:** **PROCEED WITH DYNAMIC GOVERNANCE-CONSTRAINED GGRL (DGC-GGRL)** — *with CVaR tail-risk constraints reserved as an optional Phase-2 ablation rather than bundled into the MVP.*

---

## Why This Option (and Not the Others)?

| Option | Assessment | Decision |
|---|---|---|
| **1. Proceed with Dynamic Governance-Constrained GGRL (DGC-GGRL)** | Directly fixes all 4 verified Option B failure modes (shared-encoder gradient crushing, ego-permission over-smoothing, directed-GCN norm bug, fixed-penalty unmasked objective) with the **smallest coherent contribution** that differentiates cleanly from `GS-MARL` (2026), `MAPPO-Lagrangian` (2023), and `Scal-MAPPO-L` (2024). | **SELECTED (Core MVP)** |
| **2. Pursue Risk-Sensitive (CVaR) Governance-Constrained GGRL immediately** | High variance and distributional-critic tuning overhead would confound debugging before expected-cost DGC-GGRL is even validated. Better tested as a **clean Phase-2 ablation** once core DGC-GGRL works. | Deferred to Phase-2 ablation |
| **3. Pursue a completely different research direction** | Premature — Option B proved GGRL's decoupled governance branch already helps **task return vs `GNN-Gov`** (`+26.25`, lower critic loss `3.69` vs `6.88`), and `GovernanceSpreadEnv` cleanly captures a genuine under-studied gap (dynamic heterogeneous revocation/restoration). | Rejected |
| **4. Abandon the current GGRL architecture entirely** | Unjustified before testing decoupled critic gradients, ego-governance skip conditioning, directed edge normalization, and PID-Lagrangian masked constraints — and before testing **scalability (`N>5`) and unseen revocations**, where flat `MAPPO-Gov` cannot generalize zero-shot. | Rejected |

---

## Executive Answers to the 7 Core Questions

1. **What is the strongest research opportunity?**  
   Cooperative MARL under **non-stationary, heterogeneous authorization constraints** (runtime permission revocation, reputation drift, probation, and conditional restoration), where *only a time-varying subset of agents* is constrained. This regime is largely absent from standard safe MARL benchmarks.

2. **What is the closest competing publication?**  
   **GS-MARL** — Gou, Du, and Cai, *"A graph-based safe reinforcement learning method for multi-agent cooperation,"* *Neural Networks*, vol. 199, 108693, 2026 (`10.1016/j.neunet.2026.108693`). Secondary competitors: `MAPPO-Lagrangian` / `MACPO` (Gu et al., *Artificial Intelligence*, 2023), `Scal-MAPPO-L` (Zhang et al., *NeurIPS*, 2024), and `GCBF+` (Zhang et al., *IEEE T-RO*, 2025).

3. **What is genuinely different in the proposed approach?**  
   - **Dynamic, permission-conditioned CMG** with an explicit **applicable-agent mask** $m_{i,t} = \mathbf{1}(p_{i,t} \neq \text{FULL})$ so exempt agents do not dilute constraint gradients.
   - **PID-Lagrangian dual control** (Stooke et al., 2020) over discounted masked costs to dampen overshoot during step-9 revocation / step-21 restoration switches.
   - **Decoupled dual-graph encoding + ego-governance skip connection**, separating physical proximity from directed oversight while preserving each agent's exact unsmoothed permission identity.
   - **Clean architectural honesty:** hard action shielding is optional and reported separately; local Ed25519 hash-chain logging is audit-only, distinct from the standalone 4-validator PBFT benchmark.

4. **What mathematical changes are required?**  
   Separate raw environmental reward $R_{i,t}$ from masked governance cost $m_{i,t} c_{i,t}^{\text{zone}}$; replace fixed-penalty PPO with primal-dual $\max_\theta \min_{\lambda \ge 0} J_R(\pi_\theta) - \sum_k \lambda_k(J_{C_k}(\pi_\theta) - d_k)$ using discounted applicable-normalized $J_{C_k}$, unnormalized linear advantage combination $A^{\text{net}} = A^R - \sum_k \lambda_k m A^{C_k}$ (normalized once afterward), and PID dual updates. Remember: $J_C \le d$ is an **expected-cost constraint**, *not* a hard safety guarantee.

5. **What implementation changes are required?**  
   (1) Decouple critic gradients from actor GNN encoders; (2) add `ResidualGovernanceFusion` with ego-governance skip `phi_{i,t}`; (3) add `DirectedGraphConv` fixing `PurePyTorchGCNConv`'s row-sum normalization on directed oversight edges; (4) add `PIDLagrangianController` and `DGCGGRL` (new file, keeping `algorithms/ggrl.py` intact) plus `MAPPOGovPIDL` and `GNNGovPIDL` baselines; (5) add `applicable_masks_storage` to `MultiAgentRolloutBuffer` and forbid silent live-manager fallbacks during PPO updates.

6. **What experiments would establish the contribution?**  
   Matched 7-model screening at `250k` × `5` seeds (`MAPPO`, `MAPPO-Gov`, `MAPPO-Gov-PID-L`, `GNN-MARL`, `GNN-Gov-PID-L`, `GGRL-Fixed`, `DGC-GGRL`) with strict val/test separation, isolated ablations (dual graph vs skip vs decoupling vs PID vs masking vs param sharing vs optional CVaR/shield), **`n ≥ 10` seeds** for publication claims, and **out-of-distribution generalization** tests (**`N=5 → N=8/10` scaling** and **unexpected/shifted permission revocation**).

7. **Is the redesign worth pursuing?**  
   **Yes — with disciplined stop/go gates.** Do *not* assume DGC-GGRL will beat `MAPPO-Gov-PID-L` at fixed `N=5`. Run the `2,500`-step sanity check first, then the `250k × 5`-seed screen, and evaluate honestly whether DGC-GGRL closes the compliance gap at `N=5` and generalizes better under unseen revocations and larger `N`. If flat `MAPPO-Gov-PID-L` still dominates everywhere, pivot the manuscript's central claim directly to the **benchmark/governance-constraint findings** rather than forcing a dual-GNN superiority claim.
