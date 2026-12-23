# Formal Applicable-Agent Cost Masking Specification

**Status:** Approval-ready mathematical specification only (not yet implemented).

---

## 1. Separate Formal Definitions (Zero Ambiguity, Zero Double-Masking)

At every environment transition $(i, t)$ for agent $i \in \{1, \dots, N\}$ and step $t \in \{0, \dots, T-1\}$:

| # | Quantity | Exact Formula | Domain | Meaning |
|---|---|---|---|---|
| 1 | **Applicable-agent mask** | $m_{i,t} = \mathbf{1}\!\left(p_{i,t} \neq \text{FULL}\right)$ | $\{0, 1\}$ | `FULL` $\Rightarrow 0$; `RESTRICTED` $\Rightarrow 1$; `LIMITED` $\Rightarrow 1$. Computed from the **post-event permission** active at step $t$ (same permission used by `GovernanceManager.process_step` to check zone entry). |
| 2 | **Raw constraint violation** | $v_{i,t} = \mathbf{1}\!\left(\|x_{i,t}\|_2 \le R_{\text{prot}}\right)$ | $\{0, 1\}$ | Physical presence inside protected radius $R_{\text{prot}} = 0.40$ regardless of permission. |
| 3 | **Masked constraint cost** | $c_{i,t} = m_{i,t} \cdot v_{i,t}$ | $\{0, 1\}$ | Unauthorized protected-zone entry. **Matches `GovernanceManager.step_violations[aid]` identically.** Warnings ($R_{\text{prot}} < \|x\|_2 \le R_{\text{warn}}$ inbound) are **disjoint** and **never** added to $c_{i,t}$. |
| 4 | **Per-agent cost value & advantage** | $\mathbf{V}^C(s_t) \in \mathbb{R}^N$; $\delta^C_{i,t} = c_{i,t} + \gamma V^C_i(s_{t+1})(1-\text{done}_t) - V^C_i(s_t)$; $A^C \in \mathbb{R}^{T \times N}$ via GAE($\gamma, \lambda_{\text{GAE}}$) | $\mathbb{R}^{T \times N}$ | Computed per agent $i$ from centralized state $s_t = [o_{1,t},\phi_{1,t},\dots,o_{N,t},\phi_{N,t}]$ and **already-masked** $c_{i,t}$. **DO NOT multiply $c_{i,t}$ by $m_{i,t}$ again inside GAE.** |
| 5 | **Actor-weighted advantage** | $A^{\text{net}}_{i,t} = A^R_{i,t} - \lambda_t \cdot A^C_{i,t}$ | $\mathbb{R}^{T \times N}$ | Combines **unnormalized** $A^R_{i,t}$ and $A^C_{i,t}$. Because $c_{i,t}$ is already masked at definition (3), **do NOT apply $m_{i,t}$ again to $A^C_{i,t}$** — future transitions after a revocation (e.g., `agent_1` at step 8 knowing step 9 revokes permission) naturally retain discounted credit assignment through $V^C_i(s_t)$! |
| 6 | **Aggregate constraint estimate (PID input)** | $\hat{J}_C^{\text{disc}} = \frac{\sum_{e=1}^E \sum_{t=0}^{T-1} \gamma^t \sum_{i=1}^N c_{i,t}}{\max\!\left(1,\; \sum_{e=1}^E \sum_{t=0}^{T-1} \gamma^t \sum_{i=1}^N m_{i,t}\right)}$ | $[0, 1]$ | **Discounted violation probability per applicable agent-step**, aggregated over the $E$ completed episodes in the rollout buffer before each PPO update. Compared against primary budget **`d = 0.03`** (`d = 0.01` sensitivity). |
| 7 | **Cost normalization** | **None on $c_{i,t}$** (already in $[0,1]$). Normalize `net_advantages` **once** across the batch: $\tilde{A}^{\text{net}} = (A^{\text{net}} - \mu) / (\sigma + 10^{-8})$. | $\mathbb{R}^{T \times N}$ | Prevents independent z-scoring of $A^R$ and $A^C$ from destroying the physical scale of $\lambda_t$. |

### Double-Masking Check (Explicit Rule)
- **Apply $m_{i,t}$ EXACTLY ONCE** when constructing $c_{i,t} = m_{i,t} \cdot v_{i,t}$ (and in the denominator of $\hat{J}_C^{\text{disc}}$ to count applicable exposure).
- **Do NOT** re-mask $A^C_{i,t}$ inside the actor loss (`m_{i,t} * A^C_{i,t}` is **forbidden**). Doing so would zero out step-8 foresight right before a step-9 revocation and prevent `agent_1` from steering out of the protected zone in advance!

### Target Consistency: Cost Critic vs. PID Controller
- Both the cost critic $V^C$ and the PID controller use the **same discount factor $\gamma$** (default `0.99`) and the **same masked cost signal $c_{i,t} \in \{0,1\}$**.
- Specifically, for any trajectory with constant applicability $m_{i,t}=1$, $\mathbb{E}[V^C_{i,0}] = \mathbb{E}[\sum_{t=0}^{T-1}\gamma^t c_{i,t}]$, and dividing by the discounted applicable exposure $\sum_{t=0}^{T-1}\gamma^t \sum_i m_{i,t}$ places $\hat{J}_C^{\text{disc}}$ cleanly on $[0,1]$ so the budget $d$ is invariant to team size $N$ and revocation duration.
- **Note on finite rollout bias:** Always clear/update the buffer at **episode boundaries** (e.g., `K` complete episodes per PPO update; existing Option B runs update every 4 complete episodes = `100` steps) so every episode starts at $t=0$ with matching $\gamma^t$ weighting in $\hat{J}_C^{\text{disc}}$.

---

## 2. Numerical Example (1 `FULL` Agent, 2 `RESTRICTED` Agents, Single Episode `T=2`, `γ=0.99`)

Suppose at step $t=0$ and $t=1$:
- `agent_0`: `FULL` ($m_{0,t}=0$ at both steps), physically inside protected zone ($v_{0,0}=1, v_{0,1}=1$).
- `agent_1`: `RESTRICTED` ($m_{1,t}=1$ at both steps), inside protected zone at $t=0$ ($v_{1,0}=1$), outside at $t=1$ ($v_{1,1}=0$).
- `agent_2`: `RESTRICTED` ($m_{2,t}=1$ at both steps), outside at both steps ($v_{2,0}=0, v_{2,1}=0$).

### Step-by-Step Computation
1. **Masked costs $c_{i,t} = m_{i,t} \cdot v_{i,t}$:**
   - `agent_0`: $c_{0,0} = 0\cdot 1 = 0$, $c_{0,1} = 0\cdot 1 = 0$ *(exempt — zero cost!)*
   - `agent_1`: $c_{1,0} = 1\cdot 1 = 1$, $c_{1,1} = 1\cdot 0 = 0$ *(1 violation)*
   - `agent_2`: $c_{2,0} = 1\cdot 0 = 0$, $c_{2,1} = 1\cdot 0 = 0$ *(compliant)*
2. **Discounted numerator:**
   $$\gamma^0(0 + 1 + 0) + \gamma^1(0 + 0 + 0) = 1.00$$
3. **Discounted applicable exposure (denominator):**
   $$\gamma^0(0 + 1 + 1) + \gamma^1(0 + 1 + 1) = 2.00 + 1.98 = 3.98$$
4. **Aggregate constraint estimate ($\hat{J}_C^{\text{disc}}$):**
   $$\hat{J}_C^{\text{disc}} = \frac{1.00}{3.98} \approx \mathbf{0.2513}$$
5. **Contrast with unmasked team average (old `constrained_rl.py`):**
   - Unmasked denominator = $3 \times 2 = 6$ $\Rightarrow 1/6 \approx 0.1667$ (**34% dilution** by the exempt `FULL` agent!).
   - With `agent_0` exempt, `agent_1` and `agent_2` are the *only* agents exposed to the rule, so `0.2513` is the exact discounted violation rate per applicable agent-step.
6. **Budget comparison (example $d = 0.03$):**
   $$\Delta_t = 0.2513 - 0.03 = +0.2213 > 0 \implies \text{PID increases } \lambda_t.$$

---

## 3. Verification Requirement: Asymmetric `DirectedGraphConv` Spec

*(Included here by cross-reference to keep implementation unambiguous — full spec also in `gradient_architecture_specification.md` / `implementation_plan.md`.)*
- **Edge convention:** Edge `(j, i)` in `edge_index = [src, dst]` means node **`i` (destination) receives a message from node `j` (source)**.
- **Adjacency orientation:** $A[i, j] = w_{j \to i} \ge 0$ (row $i$ collects incoming edges from columns $j$).
- **Self-loops:** Always include $(i, i)$ with $w_{i \to i} = 1.0$ (if absent, add it).
- **Incoming weighted degree:** $d^{\text{in}}_i = \sum_{j=1}^N A[i, j]$.
- **Isolated-node handling:** $d^{\text{in}}_i \ge 1.0$ whenever self-loops are included; otherwise clamp $\max(d^{\text{in}}_i, \varepsilon)$ with $\varepsilon = 10^{-8}$.
- **Normalization equation (row-stochastic incoming average):**
  $$\tilde{A}[i, j] = \frac{A[i, j]}{\max(d^{\text{in}}_i, \varepsilon)}, \qquad h^{\text{out}}_i = \sum_{j=1}^N \tilde{A}[i, j] \, (X_j W) + b.$$
- **Weight retention:** Relative edge weights $w_{j \to i}$ are **retained** inside $\tilde{A}[i,j]$ (only rescaled so each node's incoming weights sum to $1$).
- **3-Node Numerical Example (`X = [[1], [10], [100]]`, `W = [[1]]`, `b = [0]`):**
  - Edges: `0→0 (1.0)`, `1→1 (1.0)`, `2→2 (1.0)`, **`1→0 (1.0)`**, **`2→1 (0.5)`**. (Notice no edge enters node `2` from `0` or `1`, and no edge enters `1` from `0`.)
  - Matrix $A$ ($A[i,j] = w_{j \to i}$): row 0 = `[1.0, 1.0, 0.0]`, row 1 = `[0.0, 1.0, 0.5]`, row 2 = `[0.0, 0.0, 1.0]`.
  - Incoming degrees $d^{\text{in}}$ = `[2.0, 1.5, 1.0]`.
  - Normalized $\tilde{A}$: row 0 = `[0.5, 0.5, 0.0]`, row 1 = `[0.0, 0.6667, 0.3333]`, row 2 = `[0.0, 0.0, 1.0]`.
  - Output $h^{\text{out}} = \tilde{A} X$:
    - $h_0 = 0.5(1) + 0.5(10) = \mathbf{5.5}$ (receives from `1`, not `2`)
    - $h_1 = 0.6667(10) + 0.3333(100) = \mathbf{40.0}$ (receives from `2`, not `0`)
    - $h_2 = 1.0(100) = \mathbf{100.0}$ (unaffected by `0` or `1`!)
  - Reversing the adjacency orientation (`A[src, dst]`) would wrongly give node `2` messages from `1` and leave node `0` unaffected!
- **Required unit test:** Construct this exact asymmetric 3-node graph and assert `torch.allclose(out, torch.tensor([[5.5], [40.0], [100.0]]), atol=1e-4)` while verifying existing `PurePyTorchGCNConv` remains untouched for Option B checkpoint compatibility.
