# Actor–Critic Gradient Architecture Specification

**Status:** Approval-ready specification only (not yet implemented).  
**Problem solved:** Option B `full_250k` measured GGRL's shared-encoder pre-clip gradient norm at **`88.92`** (vs `15.01–17.04` for MAPPO), resulting in a **`~178×` clipping shrink** at `max_grad_norm = 0.5` because unseparated actor and critic losses jointly backpropagated into `obs_encoder`, `interaction_gnn`, `gov_encoder`, `governance_gnn`, and `fusion`.

---

## 1. Proposed Trunk Separation Decision

**Design choice (Option 1 — Recommended):** **Detached Actor-GNN Encoding + Separate Critic-Only MLPs** (no critic gradients ever touch actor GNN encoders).

Specifically:
- **Actor pathway (`actor_params` + `actor_encoder_params`):**
  - `x_i = obs_encoder(o_i)`
  - `h_i^{int} = InteractionGNN(x, G_int)`
  - `x_i^g = gov_encoder(phi_i)`
  - `h_i^{gov} = GovernanceGNN(x^g, G_gov)` *(uses `DirectedGraphConv`)*
  - `z_i = ResidualGovernanceFusion([h_i^{int} || h_i^{gov} || phi_i^{ego}])` *(ego-governance skip retains unsmoothed permission/reputation identity `phi_i`)*
  - `pi_i(a_i | z_i) = ActorHead(z_i)`
- **Reward Critic pathway (`reward_critic_params`):**
  - **Completely separate critic-only MLP trunk** outputting a **per-agent value vector** $\mathbf{V}^R(s_t) = [V^R_1(s_t), \dots, V^R_N(s_t)]^\top \in \mathbb{R}^N$.
  - Input: centralized state $s_t = [o_{1,t}, \phi_{1,t}, \dots, o_{N,t}, \phi_{N,t}] \in \mathbb{R}^{N(d_{\text{obs}} + 4)}$.
  - Trained with $\mathcal{L}_{V^R} = \alpha_V \cdot \text{MSE}(\mathbf{V}^R(s), \hat{R})$ over batch shape `(B, N)` with $\alpha_V = 0.5$.
- **Cost Critic pathway (`cost_critic_params`):**
  - **Per-agent cost critic with centralized state input** (completely separate critic-only MLP trunk, **not** a team-level scalar), outputting $\mathbf{V}^C(s_t) = [V^C_1(s_t), \dots, V^C_N(s_t)]^\top \in \mathbb{R}^N$.
  - Input: exact same centralized state $s_t \in \mathbb{R}^{N(d_{\text{obs}} + 4)}$. *(For variable-`N` scaling in Stage 5, a dedicated set/mean-pooled critic-only encoder with zero shared weights with actors or `V^R` is used.)*
  - GAE target: per-agent masked cost return $\hat{C}_{i,t} = A^C_{i,t} + V^C_i(s_t)$ with $\hat{C} \in \mathbb{R}^{T \times N}$ computed from $c_{i,t} = m_{i,t} v_{i,t}$ and $\gamma = 0.99$.
  - Trained with $\mathcal{L}_{V^C} = \alpha_C \cdot \text{MSE}(\mathbf{V}^C(s), \hat{C})$ over batch shape `(B, N)` with $\alpha_C = 0.5$.

> **Why completely separate trunks beat a shared critic trunk:** Reward returns live on scale `[-250, 0]` (`critic_loss ~ 1.5–9.4` in Option B), whereas masked zone-violation cost returns live on `[0, ~10]`. Separating `V^R` and `V^C` prevents large reward-TD errors from dominating cost-value predictions.

## 2. Exact Gradient-Flow Matrix

| Loss Term | Actor Heads (`pi`) | Actor GNN & Fusion + Ego Skip (`obs_enc`, `IG`, `gov_enc`, `GG`, `fusion`) | Reward Critic (`V^R`) | Cost Critic (`V^C`) |
|---|---|---|---|---|
| **Actor Policy Loss** ($\mathcal{L}_{\text{pol}} - \beta_{\text{ent}} \mathcal{H}$) | **YES** ($\nabla \neq 0$) | **YES** ($\nabla \neq 0$) | **NO** ($\nabla = \text{None}/0$) | **NO** ($\nabla = \text{None}/0$) |
| **Reward Critic Loss** ($\alpha_V \cdot \text{MSE}(V^R, \hat{R})$) | **NO** ($\nabla = \text{None}/0$) | **NO** ($\nabla = \text{None}/0$) | **YES** ($\nabla \neq 0$) | **NO** ($\nabla = \text{None}/0$) |
| **Cost Critic Loss** ($\alpha_C \cdot \text{MSE}(V^C, \hat{C})$) | **NO** ($\nabla = \text{None}/0$) | **NO** ($\nabla = \text{None}/0$) | **NO** ($\nabla = \text{None}/0$) | **YES** ($\nabla \neq 0$) |
| **PID-Lagrangian Dual Update** ($\lambda_t$) | **NO** (scalar detached) | **NO** (scalar detached) | **NO** | **NO** |

### Optimizer & Clipping Groups (Strictly Disjoint)
1. `actor_optimizer`: `obs_encoder`, `interaction_gnn`, `gov_encoder`, `governance_gnn`, `fusion`, `actors`.
   - Clipped cleanly with `clip_grad_norm_(..., max_grad_norm=0.5)` — separated into `actor_heads` and `actor_encoders` for diagnostic logging parity with `grad_utils.py`.
2. `reward_critic_optimizer`: `reward_critic` only (`lr = 1e-3`, `clip = 0.5`, `value_loss_coef = 0.5`).
3. `cost_critic_optimizer`: `cost_critic` only (`lr = 1e-3`, `clip = 0.5`, `cost_value_loss_coef = 0.5`).

*(No `retain_graph=True` is required because the three loss graphs are completely disjoint!)*

## 3. Ego-Governance Residual Connection

```text
z_i = LayerNorm(ReLU(W_F [h_i^int || h_i^gov || phi_i^ego] + b_F))
```
- `h_i^int` $\in \mathbb{R}^{d}$: spatial neighbor embedding from `InteractionGNN`.
- `h_i^gov` $\in \mathbb{R}^{d}$: directed governance neighbor embedding from `GovernanceGNN` (`DirectedGraphConv`).
- `phi_i^ego` $\in \mathbb{R}^{4}$: exact **unsmoothed** agent-specific governance vector `[r_norm, perm_code, v_norm, w_norm]`.
- Gradient flows directly from the actor loss through `W_F` into `phi_i^ego` projection weights, `InteractionGNN`, and `GovernanceGNN`.

## 4. Required Unit Tests (Actual Parameter Gradients, Not Just Backward Success)

1. **`test_critic_losses_zero_actor_gnn_grad`:** Run `reward_critic_loss.backward()` alone and assert `p.grad is None` (or exact `0.0`) for **every** parameter in `obs_encoder`, `interaction_gnn`, `gov_encoder`, `governance_gnn`, `fusion`, and `actors`. Repeat for `cost_critic_loss.backward()`.
2. **`test_actor_loss_nonzero_all_branches`:** Run `actor_loss.backward()` alone and assert `torch.isfinite(p.grad)` and non-zero L2 norm on `actors`, `fusion`, `interaction_gnn`, `governance_gnn`, `gov_encoder`, and `obs_encoder`.
3. **`test_critic_independence`:** Assert `reward_critic_loss.backward()` leaves `cost_critic` grads `None`, and vice versa.
4. **`test_disjoint_optimizer_coverage`:** Assert every trainable parameter in the model appears in **exactly one** optimizer and **exactly one** clipping group.
5. **`test_no_retain_graph_needed`:** Verify full PPO update executes cleanly without `retain_graph=True` and produces finite losses and updated weights on all 3 optimizers.
