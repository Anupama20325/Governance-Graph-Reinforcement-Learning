# Proposed Architecture: DGC-GGRL (Minimal Coherent Redesign)

**Status:** Design specification only (not yet implemented).  
**Guiding constraint:** Keep the smallest architectural change that directly fixes the four verified root causes from Option B (`existing_ggrl_code_audit.md`).

---

## 1. Architecture Overview

```mermaid
flowchart LR
    OBS["Local Obs o_{i,t}"] --> OE["ObsEncoder (shared optional)"]
    GOV["Stored Gov Snapshot phi_{i,t}"] --> GE["GovNodeEncoder"]
    OE --> IG["InteractionGNN (edge-norm)"]
    GE --> GG["GovernanceGNN (directed, edge-norm)"]
    IG --> FUS["Residual Graph Fusion"]
    GG --> FUS
    GOV -->|"Ego-Governance Skip (unsmoothed phi_{i,t})"| FUS
    FUS --> ACT["Actor Head pi(a_i | z_i)"]
    FUS -->|"detached or separate trunk"| RC["Reward Critic V^R(s)"]
    FUS -->|"detached or separate trunk"| CC["Cost Critic V^C(s)"]
    CC --> PID["PID-Lagrangian Dual Update (masked m_{i,t})"]
    ACT -.->|"optional, separate"| SHD["Action Shield"]
    ACT -.->|"post-step, read-only"| AUD["Audit Logger / External PBFT"]
```

## 2. Four Targeted Changes Over Option B GGRL

| # | Option B Bottleneck | Proposed DGC-GGRL Fix | Why Minimal & Justified |
|---|---|---|---|
| **1** | **Shared-encoder gradient crushing** (`88.92 → 0.50`, ~`178×` shrink from combined actor+critic grads) | **Detach critic trunk gradients** from the actor's GNN encoders (or use separate lightweight critic projection heads trained only by `critic_loss`, while actor encoders receive **only** `policy_loss - entropy_coef * H`). | Eliminates the `178×` gradient distortion immediately; lets `InteractionGNN` and `GovernanceGNN` optimize purely for policy quality and constraint satisfaction, matching modern PPO best practices. |
| **2** | **Loss of ego permission identity from over-smoothing** (`GGRL` `74.7%` vs `GNN-Gov` `81.5%`) | **Ego-governance skip connection:** `z_i = Fusion([x_i^{ego} || h_i^{int} || h_i^{gov} || phi_i^{ego}])` so the actor sees *its own exact unsmoothed permission & reputation* `phi_{i,t}` alongside relational neighbor embeddings. | Preserves the exact advantage that helped `MAPPO-Gov`/`GNN-Gov` while keeping decoupled spatial & governance graph branches for team coordination and generalization. |
| **3** | **Directed graph normalization bug** (`PurePyTorchGCNConv:L42-L50` row-sum-only norm on directed oversight edges) | Replace `PurePyTorchGCNConv` normalization with proper **in-degree/out-degree normalized message passing** (row-stochastic `D_in^{-1} A^T` for incoming oversight messages) and prune weak governance edges (e.g. `theta_edge` or top-k attention) to avoid complete-graph collapse at `N=5`. | Fixes a real mathematical bug and reduces over-smoothing without inventing a complex transformer architecture. |
| **4** | **Fixed penalty `λ=1.0` & unmasked team costs** | Add **dedicated Cost Critic $V^C$** + **PID-Lagrangian dual update** on **applicable-agent masked discounted cost** $J_C(\pi)$. Keep `raw_reward` strictly separate from `cost`. | Directly targets dynamic revocation/restoration compliance and lowers worst-seed variance (e.g., Option B seed `123`). |

## 3. Optional Parameter Sharing (Ablated, Not Forced)

- Option B GGRL uses 5 independent `DecentralizedActor` heads (`nn.ModuleDict`).
- With the **ego-governance skip connection** `phi_{i,t}` present, a **shared actor head** conditioned on `phi_{i,t}` becomes permutation-equivariant and naturally enables **zero-shot evaluation at different team sizes `N` (e.g., `N=5 → N=8` or `N=10`)**!
- Because earlier Task 4 analyses showed permission-conditioned sharing raises return but can lower compliance under unmasked rewards, **independent vs. shared actor heads will be ablated cleanly** rather than assumed.

## 4. Rollout Buffer & Temporal Alignment

Extend existing `MultiAgentRolloutBuffer` (`algorithms/buffer.py`) with two tiny per-timestep fields:
- `applicable_masks_storage: List[Dict[str, float]]` — $m_{i,t} \in \{0,1\}$ per agent.
- `cost_values_storage` — already present (`algorithms/buffer.py:L45`), now actually populated by $V^C$!
- Keep `gov_node_feats_storage`, `gov_edge_index_storage`, `gov_edge_weight_storage` strictly aligned per timestep (already verified in Option B), and **remove the silent live-`governance_manager` fallback** inside PPO update paths (raise `ValueError` if a stored snapshot is `None` during update).

## 5. Strict Separation of Optional Shield and Audit Layer

- **Action Shield (off by default):** Runs *outside* the policy network as an explicit wrapper; logged with `shield_intervention_rate`.
- **Audit Logger (`LocalEd25519AuditLogger`):** Runs *strictly post-step*, never touches rewards/gradients/observations, and is **never** called PBFT consensus.
- **PBFT Consensus Benchmark:** Remains an independent systems evaluation (4-validator network protocol latency/throughput/fault tolerance), cleanly separated from MARL learning results.
