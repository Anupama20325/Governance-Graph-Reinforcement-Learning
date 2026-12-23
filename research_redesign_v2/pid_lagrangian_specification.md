# PID-Lagrangian Controller Specification (`PIDLagrangianController`)

**Status:** Approval-ready mathematical specification only (not yet implemented).  
**Primary Literature Basis:**
- **Stooke, Achiam, and Abbeel (2020)**, *"Responsive Safety in Reinforcement Learning by PID Lagrangian Methods,"* ICML 2020, PMLR 119:9133–9143, DOI: `10.48550/arXiv.2007.03964`.
- **Tessler, Mankowitz, and Mannor (2019)**, *"Reward Constrained Policy Optimization,"* ICLR 2019, DOI: `10.48550/arXiv.1805.11074`.
- **Gu et al. (2023)**, *"Safe Multi-Agent Reinforcement Learning for Multi-Robot Control,"* *Artificial Intelligence*, vol. 319, 103905, DOI: `10.1016/j.artint.2023.103905`.
- **Zhang et al. (2022)**, *"Penalized Proximal Policy Optimization for Safe Reinforcement Learning,"* IJCAI-22, DOI: `10.24963/ijcai.2022/520`.

---

## 1. Purpose Within DGC-GGRL

The central research contribution of DGC-GGRL is **agent-specific constraint adaptation under dynamic, heterogeneous authorization changes**—*not* PID-Lagrangian control in isolation. The PID-Lagrangian controller is a **well-established stabilization mechanism** (Stooke et al., 2020) chosen to reduce multiplier overshoot and oscillation during sudden permission transitions (e.g., step-9 revocation and step-21 restoration).

> **Important caveat:** $J_C(\pi_\theta) \le d$ enforced by any Lagrangian multiplier is a **soft, expected-cost constraint**—*not* a hard per-step safety guarantee. Hard prohibition requires an external action shield (reported separately).

## 2. Mathematical Formulation (Single Constraint $K=1$, Extensible to $K \ge 1$)

Let $t \in \{0, 1, 2, \dots\}$ index **PPO policy-update iterations** (one controller update per rollout/update cycle, *not* per environment step). Let $\hat{J}_C^{(t)} \in [0, 1]$ be the **discounted, applicable-agent-masked constraint cost estimate** defined in [cost_masking_specification.md](file:///Users/lt611-21/Governance-Graph-Reinforcement-Learning/research_redesign_v2/cost_masking_specification.md), and let $d \in [0, 1]$ be the target budget.

### 2.1 Constraint Error
$$\Delta_t = \hat{J}_C^{(t)} - d$$
- $\Delta_t > 0$: constraint violated (policy exceeds budget $d$).
- $\Delta_t < 0$: constraint satisfied with margin.

### 2.2 Proportional Term (Immediate Response)
$$P_t = K_P \cdot \Delta_t$$
When a policy is safely below budget ($\Delta_t < 0$), $P_t < 0$ actively relieves penalty pressure so task return is not unnecessarily suppressed.

### 2.3 Integral Term with Anti-Windup & Optional Decay
Pure integral accumulation ($I_t = I_{t-1} + \Delta_t$) suffers **integral windup**: after a prolonged revocation-phase violation burst, $I_t$ grows very large and keeps $\lambda$ excessively high long after compliance is restored, harming task return.

We specify **clamped leaky integration with conditional anti-windup**:
$$\tilde{I}_t = \rho_I \cdot I_{t-1} + \Delta_t$$
$$I_t = \begin{cases}
\text{clip}(\tilde{I}_t,\; 0,\; I_{\max}), & \text{if } \lambda_{\text{prev}} < \lambda_{\max} \text{ or } \Delta_t < 0 \\
I_{t-1}, & \text{if } \lambda_{\text{prev}} \ge \lambda_{\max} \text{ and } \Delta_t \ge 0
\end{cases}$$
- **Non-negativity ($I_t \ge 0$):** follows Stooke et al. (2020), Eq. (7), preventing negative integral buildup while safely below budget.
- **Anti-windup:** freezes integration when $\lambda$ is already saturated at $\lambda_{\max}$ and error remains non-negative ($\Delta_t \ge 0$), while always allowing unwinding when $\Delta_t < 0$.
- **Decay factor $\rho_I \in (0, 1]$:**
  - $\rho_I = 1.0$: exact Stooke et al. (2020) integral term (default baseline for fidelity).
  - $\rho_I \in [0.95, 0.99]$: leaky decay option (explicitly ablated if windup is observed in Stage 3).
- **Bound $I_{\max} = \lambda_{\max} / \max(K_I, 10^{-8})$:** prevents unbounded internal state.

### 2.4 Derivative Term (Damping & Behavior When Violations Decrease)
Following Stooke et al. (2020), we apply exponential smoothing ($\alpha_D \in (0, 1]$) to the empirical cost estimate before differentiating to suppress rollout-sampling noise:
$$\bar{J}_C^{(t)} = (1 - \alpha_D)\,\bar{J}_C^{(t-1)} + \alpha_D\,\hat{J}_C^{(t)}$$
$$D_t = K_D \cdot \max\!\left(0,\; \bar{J}_C^{(t)} - \bar{J}_C^{(t-1)}\right)$$
**Why $\max(0, \cdot)$ matters (following Stooke et al., 2020):**
- When violations **rise** ($\bar{J}_C^{(t)} > \bar{J}_C^{(t-1)}$), $D_t > 0$ adds preemptive braking penalty before integral error accumulates.
- When violations **decrease** ($\bar{J}_C^{(t)} < \bar{J}_C^{(t-1)}$), clamping $D_t = 0$ prevents a sudden negative derivative spike from prematurely collapsing $\lambda$ to zero while violations are still above budget $d$. (Release of $\lambda$ happens smoothly via $P_t$ and decreasing $I_t$.)

### 2.5 Combined Multiplier Output & Projection
$$\lambda_t = \text{clip}\!\left(K_P \Delta_t + K_I I_t + D_t,\; 0,\; \lambda_{\max}\right)$$
Note that because `clip(..., 0, lambda_max)` is applied **after** summing $P_t + K_I I_t + D_t$, a negative $P_t$ during sustained compliance can pull $\lambda_t$ down faster than integral unwinding alone.

### 2.6 Initialization
- $\lambda_0 = \lambda_{\text{init}} = \mathbf{0.0}$ (locked user decision; matches standard Stooke et al. 2020 initialization without arbitrary initial bias).
- $I_0 = 0.0$.
- $\bar{J}_C^{(-1)}$ initialized to the first rollout's $\hat{J}_C^{(0)}$ so $D_0 = 0$ avoids a spurious startup spike.
- **Locked primary defaults** (identical validation-only tuning budget across all PID-L models): $d = \mathbf{0.03}$ (`d = 0.01` as sensitivity experiment), $K_P = 0.5$, $K_I = 0.05$, $K_D = 0.1$, $\alpha_D = 0.2$, $\rho_I = \mathbf{1.0}$ (exact Stooke et al. 2020 clamped integral with anti-windup freeze at $\lambda_{\max}$), $\lambda_{\max} = 20.0$.

### 2.7 State Serialization for Exact Checkpoint Resumption
Every checkpoint must persist the exact dictionary:
```json
{
  "step": 0,
  "lambda_val": 0.0,
  "integral_state": 0.0,
  "prev_smoothed_cost": null,
  "target_budget": 0.03,
  "kp": 0.5,
  "ki": 0.05,
  "kd": 0.1,
  "alpha_d": 0.2,
  "rho_i": 1.0,
  "lambda_max": 20.0
}
```
Resuming from a checkpoint must yield bit-identical $\lambda_{t+1}, I_{t+1}, \bar{J}_C^{(t+1)}$ given identical $\hat{J}_C^{(t+1)}$.

---

## 3. Comparison Against Standard Projected Dual Ascent

| Property | Standard Projected Dual Ascent | Proposed PID-Lagrangian |
|---|---|---|
| Update rule | $\lambda_t = \text{clip}(\lambda_{t-1} + \eta_\lambda(\hat{J}_C^{(t)} - d), 0, \lambda_{\max})$ | $\lambda_t = \text{clip}(K_P\Delta_t + K_I I_t + D_t, 0, \lambda_{\max})$ |
| Control interpretation | Pure Integral ($K_P=0, K_D=0, K_I=\eta_\lambda$) | Full PID with anti-windup |
| Step-9 revocation surge | Sluggish initial rise, then large overshoot | Immediate response via $P_t + D_t$ |
| Post-adaptation release | Slow wind-down (classic oscillation around $d$) | Faster, damped release without collapsing prematurely |
| Tuning overhead | 1 gain ($\eta_\lambda$) | 3 gains ($K_P, K_I, K_D$) + smoothing $\alpha_D$ |
| Equivalence check | Setting $K_P=0, K_D=0, \alpha_D=1, \rho_I=1, K_I=\eta_\lambda$ reproduces dual ascent closely (with $I_t \ge 0$). | Strict generalization |

## 4. Required Unconfounded Controller Ablation (Same `DGC-GGRL` Architecture)

To isolate the constraint controller cleanly — **zero architectural confounding** — Stage 4 runs all three controllers on the **exact same `DGC-GGRL` architecture** (identical `DirectedGraphConv`, ego-governance skip, decoupled per-agent `V^R(s)` and `V^C(s)`, and `clip_grad_norm_ = 0.5`):
1. **`DGC-GGRL-Fixed`:** frozen `λ_t = 1.0` (controller disabled; same `V^R`, `V^C`, and `A_net = A^R - 1.0 * A^C` structure).
2. **`DGC-GGRL-DualAscent`:** projected dual ascent (`K_P = 0, K_D = 0, K_I = η_λ = 0.05, ρ_I = 1.0, λ_0 = 0.0, d = 0.03, λ_max = 20.0`).
3. **`DGC-GGRL-PID-L`:** PID-Lagrangian (`K_P = 0.5, K_I = 0.05, K_D = 0.1, α_D = 0.2, ρ_I = 1.0, λ_0 = 0.0, d = 0.03, λ_max = 20.0`).

**Evidence required to retain PID-Lagrangian over Dual Ascent:** lower violation overshoot amplitude (variance of $\hat{J}_C^{(t)} - d$), fewer zero-crossings / oscillation cycles in $\lambda_t$, and equal-or-better final return–compliance Pareto position across matched seeds. If projected dual ascent performs equally well or better, **prefer the simpler dual-ascent controller** in the final algorithm.
