"""Lower level of stochastic DFL (SDFL): the sample average approximation (SAA) of the
mean-CVaR problem under the predicted distribution,

    min_{z,t} (1/M) sum_m f(z, t, c_m)   s.t.  budget_low <= 1^T z <= budget_high,  z >= 0,

with the task loss f of task.py and M particles c_m ~ P_theta(.|x). This is exactly the DRO
lower level of DRDFL (dro.py) with radius 0: the ambiguity set shrinks to the particle measure,
so the objective, constraints and solver are shared and only the robustness differs.

Why the exact solution map cannot be trained through
----------------------------------------------------
The SAA is a linear program (epigraph form (61) without the radius term). Its solution is a
vertex, and on this task it is almost always a single asset, z = budget_high * e_j. That vertex is
fixed by z_i = 0 (i != j) and 1^T z = budget_high, which do not involve the particles, so
dz*/dc = 0 and only t* (an order statistic of the particle losses) moves. The derivative that
implicit differentiation or CVXPYLayers returns for the exact solution therefore carries no signal
about which assets to hold.

Smoothing (training only)
-------------------------
As in IntOpt (Mandi & Guns, "Interior point solving for LP-based prediction+optimisation",
NeurIPS 2020), training uses the central-path point of the log-barrier problem at a fixed
barrier parameter mu_s instead of the vertex. This is the point that dro.py's interior-point
method stops at. It is a smooth function of the particles, is mu_s-close to the vertex, and has
SAA objective within n_barrier * mu_s = smoothing * scale of the optimum (duality gap bound).
It is differentiated implicitly as in dro.py. mu_s is a constant, given through
SolverOptions.scale, so that the implicit derivative is the exact derivative of the smoothed
map (checked against finite differences in tests/test_baselines.py).

Validation and test use the exact SAA solution (rel_tol 1e-10), i.e. the stochastic program the
predictor induces; the smoothing is only a training device.
"""

from __future__ import annotations

from .dro import DROLayer, DROSolution, SolverOptions
from .task import PortfolioTask


class SAALayer:
    """Map particles c (B, M, n) -> SAA decision (z, t); value = SAA objective at (z, t).

    smoothing=None: exact solution (rel_tol, per-problem scale), for evaluation.
    smoothing=s:    central-path point with fixed mu_s = s * scale / n_barrier, for training.
    """

    def __init__(self, task: PortfolioTask, smoothing: float | None = None, scale: float | None = None,
                 rel_tol: float = 1e-10):
        if smoothing is None:
            opts = SolverOptions(rel_tol=rel_tol)
        else:
            if not (0 < smoothing < 1) or scale is None or scale <= 0:
                raise ValueError("smoothing in (0, 1) needs a positive fixed scale")
            opts = SolverOptions(rel_tol=smoothing, scale=scale)
        self.task, self.smoothing, self.scale = task, smoothing, scale
        self._layer = DROLayer(task, p=1, opts=opts)

    def __call__(self, c) -> DROSolution:
        return self._layer(c, 0.0)
