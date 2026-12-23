# Literature Review: Safe, Graph-Based, Dynamic Governance-Constrained, Risk-Sensitive, and Verifiable MARL (2017–2026)

**Project:** Literature-Grounded Redesign of Governance Graph Reinforcement Learning (GGRL)  
**Branch:** `ggrl-redesign-v2` (base commit `8122e7c89afca5bfb96bd169f853886bce3d255e`)  
**Date:** 2026-12-23  
**Structured Companion:** [literature_matrix.csv](file:///Users/lt611-21/Governance-Graph-Reinforcement-Learning/research_redesign_v2/literature_matrix.csv) (22 verified papers)

> **Bibliographic verification note.** Every paper listed below and in `literature_matrix.csv` was verified directly against publisher/arXiv metadata during this review. One candidate DOI encountered in search results (`10.1109/JIOT.2020.3015532`) could not be independently verified and is **excluded**. Where a conference paper lacks a publisher DOI (e.g., ICLR 2019), the official DataCite arXiv DOI or ACM DL identifier is reported explicitly.

---

## Area A — Safe and Constrained Multi-Agent Reinforcement Learning

Modern constrained policy optimization rests on **Constrained Markov Decision Processes (CMDPs)** and **Constrained Markov Games (CMGs)**, maximizing expected return $J_R(\pi)$ subject to expected discounted cost bounds $J_{C_k}(\pi) \le d_k$.

1. **Achiam et al. (2017), CPO** — *Constrained Policy Optimization*, ICML 2017 (PMLR 70, `10.48550/arXiv.1705.10528`). Foundational trust-region algorithm providing monotonic reward improvement and near-satisfaction of expected cost constraints via quadratic approximation. *Limitation:* Single-agent, expensive conjugate-gradient/Fisher inversions, and expected-cost (not hard per-step) guarantees.
2. **Tessler et al. (2019), RCPO** — *Reward Constrained Policy Optimization*, ICLR 2019 (`10.48550/arXiv.1805.11074`). Replaces hard trust-region constraint solving with two-timescale primal-dual optimization using a learned Lagrange multiplier $\lambda$ updated on empirical constraint violation. *Limitation:* Single-agent; oscillation and overshoot of $\lambda$ under non-stationary rewards or constraints.
3. **Stooke et al. (2020), PID Lagrangian** — *Responsive Safety in Reinforcement Learning by PID Lagrangian Methods*, ICML 2020 (PMLR 119:9133–9143, `10.48550/arXiv.2007.03964`). Diagnoses standard dual ascent as pure integral control causing oscillation and overshoot, introducing proportional-integral-derivative (PID) updates for $\lambda$. *Relevance:* Directly addresses multiplier instability during sudden governance transitions (permission revocation/restoration).
4. **Zhang et al. (2022), P3O** — *Penalized Proximal Policy Optimization for Safe Reinforcement Learning*, IJCAI 2022 (`10.24963/ijcai.2022/520`). Eliminates dual variables by using an exact ReLU penalty function inside a first-order PPO surrogate for multi-constraint CMDPs. *Relevance:* Strong comparator to fixed-penalty GGRL and primal-dual Lagrangian methods.
5. **Yu et al. (2022), MAPPO** — *The Surprising Effectiveness of PPO in Cooperative, Multi-Agent Games*, NeurIPS 2022 (`10.48550/arXiv.2103.01955`). Establishes CTDE PPO with value normalization, proper clipping, and orthogonal initialization as a dominant cooperative MARL baseline. *Relevance:* Directly explains why our remediated `MAPPO` and `MAPPO-Gov` outperformed GGRL on `GovernanceSpreadEnv` in Option B.
6. **Gu et al. (2023), MACPO & MAPPO-Lagrangian** — *Safe Multi-Agent Reinforcement Learning for Multi-Robot Control*, *Artificial Intelligence*, vol. 319, 103905 (`10.1016/j.artint.2023.103905`, preprint `arXiv:2110.02793`). Formulates safe MARL as a CMG with sequential agent updates (MACPO) and primal-dual PPO (MAPPO-Lagrangian) on Safe Multi-Agent MuJoCo. *Limitation:* Assumes static safety cost definitions and fixed agent counts; lacks relational graph encoders and dynamic authorization transitions.
7. **Ying et al. (2023), Scalable Primal-Dual Actor-Critic** — *Scalable Primal-Dual Actor-Critic Method for Safe Multi-Agent RL with General Utilities*, NeurIPS 2023 (`10.52202/075280-1586`). Uses shadow rewards and neighborhood truncation to scale coupled multi-agent safety constraints with provable convergence properties. *Limitation:* Assumes stationary transition/constraint structure and fixed communication neighborhoods.

**Takeaway for Area A:** Standard primal-dual MARL (`MAPPO-Lagrangian`, `MACPO`, `P3O`) is mature and well-benchmarked. Simply adding a static scalar Lagrange multiplier to GGRL would be **incremental** and would likely inherit oscillation problems during step-9 revocations and step-21 restorations—whereas PID-stabilized multipliers coupled to dynamic, permission-conditioned constraints directly target the non-stationary governance regime.

---

## Area B — Graph-Based Safe Multi-Agent Reinforcement Learning

Graph-based MARL encodes variable-sized agent neighborhoods via permutation-equivariant message passing, avoiding fixed-size concatenation bottlenecks.

1. **Jiang et al. (2020), DGN** — *Graph Convolutional Reinforcement Learning*, ICLR 2020 (`10.48550/arXiv.1810.09202`). Introduces attention-based graph convolution over dynamic local observation graphs with temporal regularization. *Limitation:* Unconstrained; does not model safety costs or governance permissions.
2. **ElSayed-Aly et al. (2021), Multi-Agent Shielding** — *Safe Multi-Agent Reinforcement Learning via Shielding*, AAMAS 2021 (`10.48550/arXiv.2101.11196`, ACM DL `10.5555/3463952.3464013`), extending **Alshiekh et al. (2018)** (`10.1609/aaai.v32i1.11797`). Synthesizes centralized and factored shields from temporal-logic specifications to guarantee hard per-step safety by overriding unsafe actions. *Relevance:* Crucially distinguishes **hard action shielding** (which masks violation metrics) from **learned policy compliance**.
3. **Zhang et al. (2024), Scal-MAPPO-L** — *Scalable Constrained Policy Optimization for Safe Multi-agent Reinforcement Learning*, NeurIPS 2024 (`10.52202/079017-4400`). Scales constrained policy optimization to large agent populations via local/scalable critic and constraint approximations. *Relevance:* Direct competitor on scalability; however, constraints are static safety costs, not dynamic authorization/reputation states.
4. **Zhang et al. (2025), GCBF+** — *GCBF+: A Neural Graph Control Barrier Function Framework for Distributed Safe Multiagent Control*, *IEEE Transactions on Robotics*, vol. 41, pp. 1533–1552 (`10.1109/TRO.2025.3530348`; earlier CoRL 2023 version). Combines GNNs with control barrier functions (CBFs) for distributed collision avoidance in multi-agent systems. *Limitation:* Requires known/differentiable continuous control-affine dynamics and focuses on physical collision barriers, not discrete permission revocation/restoration.
5. **Goeckner et al. (2024), MAGEC** — *Graph Neural Network-based Multi-agent Reinforcement Learning for Resilient Distributed Coordination of Multi-Robot Systems*, arXiv:2403.13093 (`10.48550/arXiv.2403.13093`). Demonstrates GNN-MARL resilience under topology/agent failures. *Limitation:* Resilience to communication/robot failure rather than policy-level authorization constraints.
6. **Gou, Du, and Cai (2026), GS-MARL** — *A Graph-Based Safe Reinforcement Learning Method for Multi-Agent Cooperation*, *Neural Networks*, vol. 199, 108693 (`10.1016/j.neunet.2026.108693`, repo: `github.com/finleygou/GS-MARL`). **Closest competing publication.** Models multi-agent cooperation with a **single spatial/communication graph** (`MultiAgentGraphConstrainEnv`), a specialized graph share buffer, and constrained joint policy optimization across Cooperative Navigation/Polygon/Line tasks and Mecanum-wheel robot experiments. *Key differences from GGRL:* Single physical proximity graph, static collision-avoidance constraints, no heterogeneous permission hierarchy, no mid-episode revocation/restoration, no reputation dynamics, and no tamper-evident audit layer.

**Takeaway for Area B:** Single-graph safe MARL (`GS-MARL`, `GCBF+`, `Scal-MAPPO-L`) already covers scalable spatial collision avoidance. Our defensible differentiator cannot be "using a GNN for safe MARL"; it must be **handling time-varying, heterogeneous authorization constraints and reputation-dependent governance states** that are **structurally decoupled from physical proximity**.

---

## Area C — Dynamic Governance, Trust, and Adaptive Access Control

Note: Verified peer-reviewed work combining *exact* MARL + runtime permission revocation + formal constrained policy optimization is genuinely sparse, which itself highlights a real literature gap—most existing work sits in Zero Trust security, federated edge computing, or heuristic trust-aware traffic control.

1. **Bradatsch et al. (2023), ZTSFC** — *ZTSFC: A Service Function Chaining-Enabled Zero Trust Architecture*, *IEEE Access* (`10.1109/ACCESS.2023.3330706`). Dynamic authorization pipelines for zero-trust traffic inspection. *Limitation:* Systems architecture; no MARL or constrained policy optimization.
2. **Xie et al. (2024)** — *Industrial Wireless Internet Zero Trust Model: Zero Trust Meets Dynamic Federated Learning with Blockchain*, *IEEE Wireless Communications* (`10.1109/MWC.001.2300368`). Continuously adapts trust scores and access permissions in industrial wireless networks with federated learning and blockchain. *Limitation:* Focuses on federated anomaly/trust estimation rather than cooperative multi-agent control with task-compliance trade-offs.
3. **Bendiab et al. (2025)** — *Zero-Trust and Reinforcement Learning for Secure Federated Intelligence in 6G Edge Networks*, *2025 IEEE CSR* (`10.1109/CSR64739.2025.11130102`). Applies MARL inside a zero-trust architecture to govern dynamic access and resource management in 6G edge intelligence. *Limitation:* Network-level access control without explicit CMG/Lagrangian bounds or relational governance graphs.
4. **Trust-MARL (context check):** Work on trust-based MARL in vehicular merging (e.g., cooperative on-ramp merging) and decentralized anomaly detection (**TADAD**, *IEEE ICNS 2024*, `10.1109/ICNS60906.2024.10550825`) incorporates trust scoring into cooperative autonomy. *Limitation:* Trust is typically used as a heuristic reward/weight rather than a formal constraint budget with revocation/restoration semantics.

**Takeaway for Area C:** Zero-trust and trust-aware MARL papers recognize that **permissions and trust change at runtime**, but they rarely formalize this as a **constrained Markov game with time-varying constraint sets** or rigorously measure revocation-phase compliance, adaptation latency, and restoration recovery.

---

## Area D — Risk-Sensitive and CVaR-Constrained RL/MARL

Expected-cost constraints ($E[C] \le d$) allow rare but catastrophic violation bursts—exactly the failure mode observed in Option B (`GGRL` seed `123` had `9.6` violations/ep vs `1.8–2.3` on seeds `42/2026/7`).

1. **Chow et al. (2018)** — *Risk-Constrained Reinforcement Learning with Percentile Risk Criteria*, *JMLR*, vol. 18, no. 167, pp. 1–51 (`10.48550/arXiv.1512.01629`). Foundational formulation of CVaR-constrained MDPs via primal-dual actor-critic and value-at-risk threshold optimization. *Limitation:* Single-agent, stationary constraints, higher sample complexity.
2. **Yang et al. (2021), WCSAC** — *WCSAC: Worst-Case Soft Actor Critic for Safety-Constrained Reinforcement Learning*, AAAI 2021 (`10.1609/aaai.v35i12.17272`). Uses distributional safety critics to constrain upper-tail CVaR of discounted cost instead of mean cost. *Limitation:* Single-agent, continuous off-policy SAC.
3. **Shen et al. (2023), RiskQ** — *RiskQ: Risk-sensitive Multi-Agent Reinforcement Learning Value Factorization*, NeurIPS 2023 (`10.48550/arXiv.2311.01753`). Introduces Risk-sensitive Individual-Global-Max (RIGM) for VaR/distorted risk metrics in cooperative MARL value factorization. *Limitation:* Value-based Q-factorization without explicit constrained policy optimization or dynamic governance permissions.
4. **Al Maruf et al. (2024)** — *Risk-Aware Distributed Multi-Agent Reinforcement Learning*, *American Control Conference (ACC) 2024* (`10.23919/ACC60939.2024.10644829`). Distributed MARL optimizing CVaR objectives under uncertainty. *Limitation:* Static risk constraints; not designed for heterogeneous permission switching.
5. **Zhang et al. (2025), CVaR-CPO** — *CVaR-Constrained Policy Optimization for Safe Reinforcement Learning*, *IEEE TNNLS* (`10.1109/TNNLS.2023.3331304`). Derives CVaR-constrained policy optimization with theoretical probability bounds on tail violations. *Relevance:* Strong mathematical template for capping worst-case revocation-phase violation bursts, though adapting it to per-agent dynamic constraints increases complexity and variance.

**Takeaway for Area D:** Risk-sensitive (CVaR) constraints are theoretically attractive for preventing rare high-violation episodes/seeds (like GGRL seed `123`), **but** they introduce distributional-critic estimation variance that is difficult to justify *before* validating basic expected-cost constrained GGRL (`PID-Lagrangian` with separate cost critic and decoupled gradient handling). CVaR should therefore be formulated as a **well-specified Phase-2 extension / ablation**, not bundled prematurely into the core minimum viable redesign.

---

## Area E — Distributed Governance, Permissioned Ledgers, and Blockchain-MARL

1. **Liu & Li (2022)** — *Permissioned Blockchain and Deep Reinforcement Learning Enabled Security and Energy Efficient Healthcare Internet of Things*, *IEEE Access*, vol. 10, pp. 53640–53651 (`10.1109/ACCESS.2022.3176444`). Pairs permissioned ledger auditing with DRL policy optimization for access/energy management in IoT.
2. **Kim & Ibrahim (2023)** — *Byzantine-Fault-Tolerant Consensus via Reinforcement Learning for Permissioned Blockchain-Empowered V2X Network*, *IEEE Transactions on Intelligent Vehicles*, vol. 8, no. 1, pp. 172–183 (`10.1109/TIV.2022.3168575`). Uses RL to optimize BFT consensus parameters in permissioned V2X networks.
3. **Wang et al. (2024)** — *Low-Carbon Federated Multiagent-DRL Enhanced Network Slicing for Satellite Direct-to-Device Communications*, *IEEE IoT Journal*, vol. 11, no. 24, pp. 39158–39169 (`10.1109/JIOT.2024.3479779`). Coordinates multi-agent DRL with federated/ledger governance mechanisms.
4. **Liu et al. (2025), DynaShard** — *DynaShard: Secure and Adaptive Blockchain Sharding Protocol With Hybrid Consensus and Dynamic Shard Management*, *IEEE IoT Journal*, vol. 12, no. 5, pp. 5462–5475 (`10.1109/JIOT.2024.3490036`). Adaptive consensus and dynamic shard management for scalable ledger throughput.
5. **Zhu et al. (2025)** — *Secure Consensus Control on Multi-Agent Systems Based on Improved PBFT and Raft Blockchain Consensus Algorithms*, *IEEE/CAA Journal of Automatica Sinica*, vol. 12, no. 7, pp. 1407–1417 (`10.1109/JAS.2025.125300`). Integrates improved PBFT and Raft consensus to secure multi-agent control consensus against malicious tampering.

**Takeaway for Area E:** High-venue blockchain-MARL papers draw a **clean architectural boundary** between (i) online control/policy optimization and (ii) distributed consensus/ledger verification. Our Option B result (`Full-GGRL` vs `GGRL-NoBlockchain` max diff = `0.00e+00`) confirms that **local Ed25519 hash-chain logging is strictly post-step audit logging, not PBFT consensus**, and must be presented separately from policy learning claims.

---

## Cross-Area Synthesis

| What Is Already Solved | What Remains Under-Addressed | Implication for GGRL Redesign |
|---|---|---|
| Single-graph spatial safe MARL (`GS-MARL`, `GCBF+`, `Scal-MAPPO-L`) | **Time-varying, heterogeneous authorization constraints** (revocation, probation, restoration) coupled to agent reputation | Make **dynamic permission-conditioned constraints**—not spatial graph encoding alone—the core problem |
| Static primal-dual MARL (`MAPPO-Lagrangian`, `MACPO`) | **Multiplier overshoot/lag during abrupt policy switches** & **applicable-agent masking** when only a subset of agents is constrained | Use **PID-Lagrangian dual updates** with **per-agent constraint masks** $m_{i,t} \in \{0,1\}$ |
| Hard action shielding (`Alshiekh 2018`, `ElSayed-Aly 2021`) | Distinguishing *learned compliance* from *externally masked compliance* | Keep action shielding strictly **optional and reported separately** |
| Local hash-chain logging vs. BFT consensus | Honest separation of verifiable audit trail from policy optimization | Keep Ed25519 logging labeled as **audit-only**, separate from the 4-validator PBFT benchmark |
