"""
PID-Lagrangian Dual Controller for Dynamic Governance-Constrained MARL.

Reference:
    Stooke, Achiam, and Abbeel (2020), "Responsive Safety in Reinforcement Learning
    by PID Lagrangian Methods," ICML 2020, PMLR 119:9133-9143.
    DOI: 10.48550/arXiv.2007.03964

Formulation (per PPO policy-update iteration t):
    Delta_t   = J_C^(t) - d
    P_t       = K_P * Delta_t
    I_tilde_t = rho_I * I_{t-1} + Delta_t
    I_t       = I_{t-1}  if (lambda_prev >= lambda_max and Delta_t >= 0)
                else clip(I_tilde_t, 0, I_max)
    J_bar_t   = (1 - alpha_D) * J_bar_{t-1} + alpha_D * J_C^(t)
    D_t       = K_D * max(0, J_bar_t - J_bar_{t-1})
    lambda_t  = clip(P_t + K_I * I_t + D_t, 0, lambda_max)

Locked primary defaults (research_redesign_v2):
    d = 0.03, lambda_0 = 0.0, K_P = 0.5, K_I = 0.05, K_D = 0.1,
    alpha_D = 0.2, rho_I = 1.0, lambda_max = 20.0
"""

from typing import Any, Dict, Optional


class PIDLagrangianController:
    """
    Stateful PID-Lagrangian multiplier controller with anti-windup,
    smoothed positive-only derivative damping, and exact checkpoint serialization.

    Setting kp=0.0, kd=0.0, alpha_d=1.0, rho_i=1.0, ki=eta_lambda yields
    projected dual ascent with non-negative integral clamping.
    """

    def __init__(
        self,
        target_budget: float = 0.03,
        lambda_init: float = 0.0,
        kp: float = 0.5,
        ki: float = 0.05,
        kd: float = 0.1,
        alpha_d: float = 0.2,
        rho_i: float = 1.0,
        lambda_max: float = 20.0,
        fixed_lambda: Optional[float] = None,
    ):
        self.target_budget = float(target_budget)
        self.lambda_init = float(lambda_init)
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.alpha_d = float(alpha_d)
        self.rho_i = float(rho_i)
        self.lambda_max = float(lambda_max)
        self.fixed_lambda = float(fixed_lambda) if fixed_lambda is not None else None

        if not (0.0 < self.alpha_d <= 1.0):
            raise ValueError(f"alpha_d must be in (0, 1], got {self.alpha_d}")
        if not (0.0 < self.rho_i <= 1.0):
            raise ValueError(f"rho_i must be in (0, 1], got {self.rho_i}")
        if self.lambda_max < 0.0:
            raise ValueError(f"lambda_max must be >= 0, got {self.lambda_max}")

        self.i_max = self.lambda_max / max(self.ki, 1e-8)

        # Mutable controller state
        self.step_count: int = 0
        self.lambda_val: float = self.fixed_lambda if self.fixed_lambda is not None else self.lambda_init
        self.integral_state: float = 0.0
        self.prev_smoothed_cost: Optional[float] = None

    @property
    def value(self) -> float:
        return float(self.lambda_val)

    def update(self, empirical_cost: float) -> Dict[str, float]:
        """
        Perform one PID-Lagrangian dual update given rollout cost estimate J_C^(t).

        Returns:
            Diagnostic dictionary containing lambda_val, error, p_term, i_term,
            d_term, integral_state, smoothed_cost, and empirical_cost.
        """
        cost = float(empirical_cost)

        if self.fixed_lambda is not None:
            self.step_count += 1
            self.lambda_val = self.fixed_lambda
            return {
                "lambda_val": self.lambda_val,
                "error": cost - self.target_budget,
                "p_term": 0.0,
                "i_term": 0.0,
                "d_term": 0.0,
                "integral_state": self.integral_state,
                "smoothed_cost": cost,
                "empirical_cost": cost,
            }

        error = cost - self.target_budget
        p_term = self.kp * error

        # Conditional anti-windup integral update
        if self.lambda_val >= self.lambda_max and error >= 0.0:
            new_integral = self.integral_state
        else:
            raw_integral = self.rho_i * self.integral_state + error
            new_integral = max(0.0, min(raw_integral, self.i_max))
        self.integral_state = float(new_integral)
        i_term = self.ki * self.integral_state

        # Exponentially smoothed positive-only derivative term
        if self.prev_smoothed_cost is None:
            smoothed_cost = cost
            d_term = 0.0
        else:
            smoothed_cost = (1.0 - self.alpha_d) * self.prev_smoothed_cost + self.alpha_d * cost
            d_term = self.kd * max(0.0, smoothed_cost - self.prev_smoothed_cost)
        self.prev_smoothed_cost = float(smoothed_cost)

        # Combine and project onto [0, lambda_max]
        raw_lambda = p_term + i_term + d_term
        self.lambda_val = float(max(0.0, min(raw_lambda, self.lambda_max)))
        self.step_count += 1

        return {
            "lambda_val": self.lambda_val,
            "error": float(error),
            "p_term": float(p_term),
            "i_term": float(i_term),
            "d_term": float(d_term),
            "integral_state": self.integral_state,
            "smoothed_cost": float(smoothed_cost),
            "empirical_cost": cost,
        }

    def state_dict(self) -> Dict[str, Any]:
        """Serialize complete controller state for exact checkpoint resumption."""
        return {
            "step": int(self.step_count),
            "lambda_val": float(self.lambda_val),
            "integral_state": float(self.integral_state),
            "prev_smoothed_cost": (
                None if self.prev_smoothed_cost is None else float(self.prev_smoothed_cost)
            ),
            "target_budget": float(self.target_budget),
            "lambda_init": float(self.lambda_init),
            "kp": float(self.kp),
            "ki": float(self.ki),
            "kd": float(self.kd),
            "alpha_d": float(self.alpha_d),
            "rho_i": float(self.rho_i),
            "lambda_max": float(self.lambda_max),
            "fixed_lambda": self.fixed_lambda,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore complete controller state exactly from serialized dict."""
        self.step_count = int(state["step"])
        self.lambda_val = float(state["lambda_val"])
        self.integral_state = float(state["integral_state"])
        prev = state.get("prev_smoothed_cost")
        self.prev_smoothed_cost = None if prev is None else float(prev)
        self.target_budget = float(state["target_budget"])
        self.lambda_init = float(state.get("lambda_init", self.lambda_init))
        self.kp = float(state["kp"])
        self.ki = float(state["ki"])
        self.kd = float(state["kd"])
        self.alpha_d = float(state["alpha_d"])
        self.rho_i = float(state["rho_i"])
        self.lambda_max = float(state["lambda_max"])
        self.fixed_lambda = (
            None if state.get("fixed_lambda") is None else float(state["fixed_lambda"])
        )
        self.i_max = self.lambda_max / max(self.ki, 1e-8)

    @classmethod
    def make_fixed(cls, lambda_val: float = 1.0, target_budget: float = 0.03) -> "PIDLagrangianController":
        """Create a frozen fixed-penalty controller (DGC-GGRL-Fixed)."""
        return cls(target_budget=target_budget, lambda_init=lambda_val, fixed_lambda=lambda_val)

    @classmethod
    def make_dual_ascent(
        cls,
        target_budget: float = 0.03,
        eta_lambda: float = 0.05,
        lambda_init: float = 0.0,
        lambda_max: float = 20.0,
    ) -> "PIDLagrangianController":
        """Create a projected dual ascent controller (K_P=0, K_D=0, K_I=eta_lambda)."""
        return cls(
            target_budget=target_budget,
            lambda_init=lambda_init,
            kp=0.0,
            ki=eta_lambda,
            kd=0.0,
            alpha_d=1.0,
            rho_i=1.0,
            lambda_max=lambda_max,
        )
