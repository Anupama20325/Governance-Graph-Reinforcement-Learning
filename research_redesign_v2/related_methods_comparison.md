# Related Methods Comparison

Direct structural comparison of the proposed **Dynamic Governance-Constrained GGRL (DGC-GGRL)** against the six closest competing families in the verified literature (`2017–2026`).

| Dimension | Existing GGRL (Option B) | **GS-MARL** (Gou et al., *Neural Netw.* 2026) | **MACPO** (Gu et al., *Artif. Intell.* 2023) | **MAPPO-Lagrangian** (Gu et al., *Artif. Intell.* 2023) | **Scal-MAPPO-L** (Zhang et al., *NeurIPS* 2024) | **GCBF+** (Zhang et al., *IEEE T-RO* 2025) | **Zero-Trust / Dynamic AC MARL** (e.g., Bendiab et al., 2025) | **Proposed DGC-GGRL** (Redesign Target) |
|---|---|---|---|---|---|---|---|---|
| **Primary citation** | This repo (`8122e7c`) | `10.1016/j.neunet.2026.108693` | `10.1016/j.artint.2023.103905` | `10.1016/j.artint.2023.103905` | `10.52202/079017-4400` | `10.1109/TRO.2025.3530348` | `10.1109/CSR64739.2025.11130102` | Redesign proposal (not yet implemented) |
| **Optimization framework** | Unconstrained PPO + fixed penalty `λ=1.0` | Constrained joint policy optimization (CMG) | Sequential trust-region CMG (HATRPO-style) | Primal-dual PPO with scalar λ | Scalable primal-dual PPO | Neural CBF QP/safety filter | Unconstrained RL / heuristic trust | **PID-Lagrangian CMG** with separate cost critic(s) |
| **Graph topology** | Dual GCN (spatial + governance), smoothed at `N=5` | **Single** spatial/comm proximity graph | None (flat state vector) | None (flat state vector) | Scalable local/decomposed | **Single** spatial proximity graph | None / network flow graph | **Dual graph** (spatial + directed governance) + **ego-governance skip connection** |
| **Constraint type** | Static binary zone violation | Static collision avoidance | Static robot safety cost | Static team/agent safety cost | Static large-scale safety cost | Static physical safe set (forward invariance) | Access/anomaly policies (no CMG bound) | **Dynamic, permission-conditioned** zone/role constraints |
| **Heterogeneous permissions** | Yes (`FULL`/`RESTRICTED`/`LIMITED`) | No (homogeneous agents) | No (homogeneous / fixed roles) | Optional via obs only | No (homogeneous scaling) | No (homogeneous safety specs) | Yes (trust/access tiers) | **Yes** — explicit **applicable-agent mask** $m_{i,t}(p_{i,t}) \in \{0,1\}$ |
| **Runtime revocation & restoration** | Yes (steps 9, 16, 21) | No | No | No | No | No | Partial (trust drift) | **Yes** — evaluated across initial, revocation, probation, restoration phases |
| **Constraint budget** | None (fixed penalty) | Static $d$ | Static $d$ | Static $d$ | Static $d$ | Hard barrier $h(x) \ge 0$ | None | **Dynamic / phase- & role-aware** $d_{k,t}$ (ablated vs static $d$) |
| **Multiplier stabilization** | N/A | Dual / constrained solver | Line search + backtracking | Pure integral dual ascent | Scalable dual update | N/A | N/A | **PID-Lagrangian** (Stooke et al., 2020) to dampen switch overshoot |
| **Tail-risk (CVaR) support** | No | No | No | No | No | Worst-case barrier (deterministic) | No | **Optional Phase-2 ablation** (not core MVP) |
| **Hard action shielding** | No | No | No | No | No | Yes (CBF filter) | Policy enforcement point | **Strictly optional & separately reported** |
| **Verifiable audit layer** | Local Ed25519 hash chain (audit-only, *not* PBFT) | No | No | No | No | No | Ledger/zero-trust optional | **Explicitly separated** post-step audit (Ed25519 or external 4-validator PBFT benchmark) |
| **Action space** | Discrete (5 actions, MPE) | Discrete/continuous MPE + robots | Continuous (Safe MA-MuJoCo) | Continuous (Safe MA-MuJoCo) | Continuous/discrete multi-agent | Continuous control-affine | Discrete/resource allocation | Discrete (MPE `GovernanceSpreadEnv` + future task-allocation env) |

### Key Analytical Takeaway

1. **GS-MARL (2026)** is the single closest competitor because it combines GNN message passing with constrained multi-agent policy optimization on MPE-derived tasks.
2. However, **none** of `GS-MARL`, `MACPO`, `MAPPO-Lagrangian`, `Scal-MAPPO-L`, or `GCBF+` model:
   - **Time-varying heterogeneous permission levels** (`FULL`, `RESTRICTED`, `LIMITED`) with conditional revocation/restoration;
   - **Applicable-agent constraint masking** so exempt (`FULL`) agents do not dilute violation signals or trigger spurious dual updates; or
   - **Dual-graph decoupling** of physical proximity from governance authority **with** an ego-governance skip connection to prevent over-smoothing.
3. Conversely, the **Option B benchmark proves** that our current implementation does **not** yet exploit these properties effectively because of shared-encoder gradient clipping, over-smoothing, and fixed-penalty optimization.
