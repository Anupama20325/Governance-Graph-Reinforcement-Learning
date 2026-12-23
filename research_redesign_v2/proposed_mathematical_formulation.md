# Proposed Mathematical Formulation: Dynamic Governance-Constrained Markov Game (DG-CMG)

**Status:** Design specification only (not yet implemented).

---

## 1. Formal Problem: Dynamic Governance-Constrained Markov Game

We formalize dynamic governance-sensitive multi-agent cooperation as a **Dynamic Governance-Constrained Markov Game (DG-CMG)**:

$$\mathcal{M}_{\text{gov}} = \langle \mathcal{N}, \mathcal{S}, \{\mathcal{O}_i\}, \{\mathcal{A}_i\}, \mathcal{P}, \{R_i\}, \{C_{k,i}\}, \mathcal{G}^{\text{int}}_t, \mathcal{G}^{\text{gov}}_t, \mathcal{U}, \gamma, \{d_k\} \rangle$$

where:
- $\mathcal{N} = \{1, \dots, N\}$ is the agent set;
- $\mathcal{G}^{\text{int}}_t = (\mathcal{N}, \mathcal{E}^{\text{int}}_t, W^{\text{int}}_t)$ is the physical proximity interaction graph at step $t$;
- $\mathcal{G}^{\text{gov}}_t = (\mathcal{N}, \mathcal{E}^{\text{gov}}_t, W^{\text{gov}}_t)$ is the governance graph built from time-varying agent profiles $\phi_{i,t} = (r_{i,t}, p_{i,t}, \tilde{v}_{i,t}, \tilde{w}_{i,t})$;
- $p_{i,t} \in \{\text{LIMITED}=0, \text{RESTRICTED}=1, \text{FULL}=2\}$ evolves under the deterministic governance transition kernel $\mathcal{U}$ (revocation, reputation drift, conditional restoration);
- $R_{i,t}$ is the **raw environmental reward** (never mixed with violation penalties).

## 2. Explicit Governance Cost & Applicable-Agent Mask (No Double-Counting)

Let $\mathbf{1}\{\cdot\}$ be the indicator function. For `GovernanceSpreadEnv`, the **primary governance constraint** is unauthorized protected-zone entry:

$$c_{i,t}^{\text{zone}} = m_{i,t} \cdot \mathbf{1}\!\left(\|x_{i,t}\|_2 \le R_{\text{prot}}\right) \in \{0, 1\}$$

where the **applicable-agent mask** is:

$$m_{i,t} = \mathbf{1}\!\left(p_{i,t} \neq \text{FULL}\right) \in \{0, 1\}.$$

**Why masking matters:**
1. When `agent_0` or `agent_1` has `FULL` permission, $m_{i,t} = 0$: it is *exempt* from the protected-zone constraint.
2. When `agent_1` is revoked at step $9$ (`FULL → RESTRICTED`), $m_{1,9} = 1$: it immediately becomes subject to $c_{1,t}^{\text{zone}}$.
3. When `agent_1` is restored at step $21$, $m_{1,21} = 0$ again.
4. **Warnings are NOT violations** and are **NOT** added into $c^{\text{zone}}_{i,t}$ (preventing double-counting of the same boundary approach). If a secondary warning constraint is ever tested in an ablation, it is kept as a separate constraint $c^{\text{warn}}_{i,t}$ with its own budget $d_{\text{warn}}$ and mutually exclusive indicator:
   $$c^{\text{warn}}_{i,t} = m_{i,t} \cdot \mathbf{1}\!\left(R_{\text{prot}} < \|x_{i,t}\|_2 \le R_{\text{warn}} \;\wedge\; \text{inbound}\right).$$

**Avoidance of double-counting:** $c^{\text{zone}}_{i,t}$ and $c^{\text{warn}}_{i,t}$ have disjoint spatial predicates ($\|x\|_2 \le R_{\text{prot}}$ vs. $R_{\text{prot}} < \|x\|_2 \le R_{\text{warn}}$), so at most one can equal $1$ for any agent-step $(i,t)$.

**Recommended MVP constraint count:** Start with **$K = 1$** (`zone` violation) in the core formulation, and add phase/warning constraints strictly as controlled ablations. Splitting `zone` into `initial`/`revocation`/`restoration` constraints would artificially partition a single event indicator; instead, evaluate those phases diagnostically.

## 3. Discounted Objective and Constraint Budget Consistency

In existing `algorithms/constrained_rl.py:L149-L162`, the cost critic estimates **discounted** GAE returns while the dual update uses **undiscounted** step-mean cost. The redesign eliminates that mismatch:

- **Reward objective:**
  $$J_R(\pi_\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\sum_{t=0}^{T-1} \gamma^t \frac{1}{N} \sum_{i=1}^{N} R_{i,t}\right]$$
- **Masked per-agent-applicable discounted cost** (normalized by the number of applicable agent-steps to prevent exempt `FULL` agents from diluting the violation signal):
  $$J_{C_k}(\pi_\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\frac{\sum_{t=0}^{T-1} \gamma^t \sum_{i=1}^{N} m_{i,t} c_{k,i,t}}{\max\!\left(1, \sum_{t=0}^{T-1} \gamma^t \sum_{i=1}^{N} m_{i,t}\right)}\right]$$
  Because $c_{k,i,t} \in \{0,1\}$, $J_{C_k}(\pi_\theta) \in [0, 1]$ represents the **discounted violation probability per applicable agent-step** — directly interpretable and comparable across changing team sizes $N$ and revocation schedules.
- **Role/team-level vs. per-agent constraints:**
  - *Team-level masked:* single $J_C(\pi_\theta) \le d$ (MVP default).
  - *Role-level / per-permission:* separate constraints for `RESTRICTED` ($k=\text{res}$) and `LIMITED` ($k=\text{lim}$), with dynamic/role budgets $d_{\text{res}}, d_{\text{lim}}$. Note: **do not** assign a separate multiplier to every individual agent index $i$ when parameter sharing is enabled, because agent indices may change across team sizes $N$.

**Constraint budgets (starting proposal, to be validated on held-out dev runs):**
- Strict target: $d = 0.01$ (≤1% discounted violation probability per applicable agent-step)
- Moderate target: $d = 0.03$ (comparable to Option B `MAPPO` ~`0.011–0.013` unmasked)
- **Expected-cost guarantee caveat:** $J_{C_k}(\pi_\theta) \le d_k$ is a **soft, expected-cost constraint**—*not* a hard per-step safety guarantee. Hard prevention requires an optional action shield (Section 6).

## 4. Primal-Dual Lagrangian Formulation with PID Stabilization

The saddle-point problem is:

$$\max_{\theta} \min_{\boldsymbol{\lambda} \ge 0} \mathcal{L}(\theta, \boldsymbol{\lambda}) = J_R(\pi_\theta) - \sum_{k=1}^K \lambda_k \left(J_{C_k}(\pi_\theta) - d_k\right).$$

**Policy advantage (separate reward and cost critics):**

$$A^{\text{net}}_{i,t} = A^R_{i,t} - \sum_{k=1}^K \lambda_k \, m_{i,t} \, A^{C_k}_{i,t}$$

where:
- $A^R_{i,t}$ is computed via GAE using the **raw environmental reward** $R_{i,t}$ and reward critic $V^R_\phi$;
- $A^{C_k}_{i,t}$ is computed via GAE using the **masked governance cost** $m_{i,t} c_{k,i,t}$ and cost critic $V^{C_k}_\psi$.
- **Critical normalization rule:** Do *not* independently z-score $A^R$ and $A^C$ before weighting by $\lambda_k$ (which destroys the physical meaning of $\lambda_k$). Compute `net_advantages = A_R - sum_k lambda_k * m * A_Ck`, then normalize `net_advantages` once across the batch.

**PID-Lagrangian dual update (Stooke et al., ICML 2020):**

Instead of pure integral dual ascent ($\lambda \leftarrow \max(0, \lambda + \eta_\lambda \Delta_t)$), which oscillates around revocation/restoration switches:

$$\Delta_t = \hat{J}_{C_k}^{(t)} - d_k$$
$$I_t = \max\!\left(0,\, I_{t-1} + \Delta_t\right), \qquad D_t = \max\!\left(0,\, \hat{J}_{C_k}^{(t)} - \hat{J}_{C_k}^{(t-1)}\right)$$
$$\lambda_k^{(t)} = \text{clip}\!\left(K_P \max(0, \Delta_t) + K_I I_t + K_D D_t,\; 0,\; \lambda_{\max}\right).$$

- $K_P$: immediate reaction when a revocation triggers violations.
- $K_I$: eliminates steady-state violation offset.
- $K_D$: dampens overshoot as violations fall after policy adaptation.
- Starting defaults: $K_P = 0.5$, $K_I = 0.05$, $K_D = 0.1$, $\lambda_{\max} = 20.0$ (tuned on `VAL_SEEDS`, never `TEST_SEEDS`).

## 5. Optional Phase-2 Extension: CVaR Tail-Risk Constraint

To address rare worst-seed violation bursts (e.g., Option B `GGRL` seed `123`: `9.6` viol/ep), an optional **ablation** replaces expected cost $J_C$ with **Conditional Value-at-Risk** at confidence level $\alpha \in \{0.8, 0.9\}$:

$$\text{CVaR}_\alpha(Z_C) = \min_{\nu \in \mathbb{R}} \left\{ \nu + \frac{1}{1-\alpha} \mathbb{E}\left[(Z_C - \nu)_+\right] \right\} \le d_{\text{cvar}}$$

where $Z_C$ is the episode-level applicable violation return. This is **explicitly deferred to a Phase-2 ablation** after the core expected-cost PID-Lagrangian DGC-GGRL is verified.

## 6. Optional Separate Action Shield (Not Part of Learning Objective)

If hard per-step prohibition is required in deployment, a preemptive action mask $\mathcal{M}_{\text{shield}}(s_t, p_{i,t})$ blocks actions predicted to step into $\|x_{i,t+1}\|_2 \le R_{\text{prot}}$ when $m_{i,t} = 1$.

- **Reporting rule:** Shielded and unshielded runs must **never** be mixed in the same compliance table. Shielded runs report `shield_intervention_rate` alongside `post_shield_violation_rate` (analogous to ElSayed-Aly et al., AAMAS 2021).
