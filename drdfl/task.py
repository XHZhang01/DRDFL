"""Portfolio mean-CVaR task of Section 5.2 / Appendix L.

The decision is z_bar = (z, t): portfolio weights z and the CVaR auxiliary t.
The task loss (76)-(77) is the maximum of two pieces that are affine in c:

    f(z, t, c) = max{ l_1, l_2 },
    l_1 = -c^T z + beta t,
    l_2 = -(1 + beta/alpha) c^T z + beta (1 - 1/alpha) t
        = -c^T z + beta t + (beta/alpha)(-c^T z - t)_+   (as a maximum),

so a_1 = -z, a_2 = -A z with A := 1 + beta/alpha, and the Lipschitz constant of
f in c is L(z) = A ||z||_2 (Euclidean ground metric). The feasible set (78) is
budget_low <= 1^T z <= budget_high, z >= 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, identity, vstack


@dataclass(frozen=True)
class PortfolioTask:
    beta: float = 0.2            # weight of CVaR in E[-c^T z] + beta CVaR_alpha(-c^T z)
    alpha: float = 0.1           # CVaR tail probability (confidence level 1 - alpha)
    budget_low: float = 0.99
    budget_high: float = 1.0

    def __post_init__(self):
        if not (0 < self.alpha < 1 and self.beta >= 0):
            raise ValueError("need 0 < alpha < 1 and beta >= 0")
        if not 0 < self.budget_low < self.budget_high:
            raise ValueError("need 0 < budget_low < budget_high (strict feasibility, Assumption 2.2)")

    @property
    def slope_ratio(self) -> float:
        """A = 1 + beta/alpha, so that a_2 = A a_1 and L(z) = A ||z||_2."""
        return 1.0 + self.beta / self.alpha

    # ------------------------------------------------------------------ loss
    def loss(self, z, t, c):
        """f(z, t, c) for z (..., n), t (...), c (..., S, n). Returns (..., S)."""
        port = -(c @ z.unsqueeze(-1)).squeeze(-1)                 # -c^T z
        t = t.unsqueeze(-1)
        return port + self.beta * t + (self.beta / self.alpha) * torch.relu(port - t)

    def lipschitz(self, z):
        """L(z) = max_k ||a_k(z)||_2 = A ||z||_2."""
        return self.slope_ratio * torch.linalg.vector_norm(z, dim=-1)

    # ------------------------------------------------------------------ oracle
    def hindsight_optimum(self, c: np.ndarray):
        """min over feasible (z, t) of (1/S) sum_j f(z, t, c_j), solved exactly as an LP (HiGHS).

        This is the second term of the task regret R_i in Section 5. Returns (z, t, value).
        """
        c = np.asarray(c, dtype=float)
        S, n = c.shape
        b, a = self.beta, self.alpha
        # variables (z, t, u), u_j >= (-c_j^T z - t)_+ ;  objective mean(-c z) + b t + b/(a S) sum u
        obj = np.concatenate([-c.mean(0), [b], np.full(S, b / (a * S))])
        A_tail = hstack([csr_matrix(-c), csr_matrix(-np.ones((S, 1))), -identity(S)])
        budget = np.concatenate([np.ones(n), [0.0], np.zeros(S)])
        A_ub = vstack([A_tail, csr_matrix(budget[None]), csr_matrix(-budget[None])])
        b_ub = np.concatenate([np.zeros(S), [self.budget_high, -self.budget_low]])
        bounds = [(0, None)] * n + [(None, None)] + [(0, None)] * S
        res = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.status != 0:
            raise RuntimeError(f"hindsight LP failed: {res.message}")
        return res.x[:n], float(res.x[n]), float(res.fun)
