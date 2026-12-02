"""Solver interface for the Stage C quadratic programs.

Problems use the OSQP form::

    minimize    0.5 x'Px + q'x
    subject to  lower <= A x <= upper

The planner depends only on :class:`QPSolver`, so another sparse QP solver (or
a deterministic stub in tests) can be substituted without touching the
optimizer. Clarabel (interior point) is the default because the
minimum-curvature Hessian is ill-conditioned (curvature has a near-null space
on straights), which stalls first-order ADMM; OSQP is provided as an
alternative. Both are imported lazily and a missing package is reported as an
explicit solver-unavailable failure rather than a silent fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Optional, Protocol

import numpy as np
import scipy.sparse as sp


class SolverUnavailable(RuntimeError):
    """The configured QP solver package is not installed."""


@dataclass(frozen=True)
class QPProblem:
    P: sp.spmatrix
    q: np.ndarray
    A: sp.spmatrix
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class QPSolution:
    x: Optional[np.ndarray]
    status: str
    objective: float
    iterations: int
    solve_time_s: float

    @property
    def solved(self) -> bool:
        return self.status == "solved" and self.x is not None and bool(
            np.isfinite(self.x).all()
        )


class QPSolver(Protocol):
    def solve(
        self, problem: QPProblem, warm_start: Optional[np.ndarray] = None
    ) -> QPSolution: ...


class OSQPSolver:
    """OSQP (Stellato et al., 2020) with tight tolerances and no polishing.

    Only status ``solved`` is accepted. ``solved inaccurate`` is reported as
    a failure so callers never consume a poorly converged line.
    """

    def __init__(
        self,
        eps_abs: float = 1e-7,
        eps_rel: float = 1e-7,
        max_iter: int = 40000,
    ) -> None:
        self.eps_abs, self.eps_rel, self.max_iter = eps_abs, eps_rel, max_iter

    def solve(
        self, problem: QPProblem, warm_start: Optional[np.ndarray] = None
    ) -> QPSolution:
        try:
            import osqp
        except ImportError as error:  # pragma: no cover - environment dependent
            raise SolverUnavailable("osqp is not installed") from error
        started = perf_counter()
        solver = osqp.OSQP()
        solver.setup(
            P=sp.triu(problem.P).tocsc(),
            q=problem.q,
            A=problem.A.tocsc(),
            l=problem.lower,
            u=problem.upper,
            eps_abs=self.eps_abs,
            eps_rel=self.eps_rel,
            max_iter=self.max_iter,
            polishing=False,
            verbose=False,
        )
        if warm_start is not None:
            solver.warm_start(x=warm_start)
        result = solver.solve()
        status = str(result.info.status).lower()
        x = None if result.x is None else np.asarray(result.x, dtype=float)
        objective = float(result.info.obj_val) if np.isfinite(result.info.obj_val) else float("nan")
        return QPSolution(
            x=x,
            status=status,
            objective=objective,
            iterations=int(result.info.iter),
            solve_time_s=perf_counter() - started,
        )


class ClarabelSolver:
    """Clarabel interior-point solver (Goulart & Chen, 2024).

    Two-sided rows ``lower <= Ax <= upper`` are converted to Clarabel's
    ``Ax + s = b, s >= 0`` form; equal bounds become equalities. Only status
    ``solved`` is accepted (``almost solved`` is reported as a failure).
    """

    def __init__(self, tolerance: float = 1e-9, max_iter: int = 200) -> None:
        self.tolerance, self.max_iter = tolerance, max_iter

    def solve(
        self, problem: QPProblem, warm_start: Optional[np.ndarray] = None
    ) -> QPSolution:
        try:
            import clarabel
        except ImportError as error:  # pragma: no cover - environment dependent
            raise SolverUnavailable("clarabel is not installed") from error
        started = perf_counter()
        a = problem.A.tocsr()
        lower, upper = problem.lower, problem.upper
        equal = np.isfinite(lower) & np.isfinite(upper) & (np.abs(upper - lower) < 1e-12)
        has_upper = np.isfinite(upper) & ~equal
        has_lower = np.isfinite(lower) & ~equal
        blocks, rhs, cones = [], [], []
        if equal.any():
            blocks.append(a[equal])
            rhs.append(upper[equal])
            cones.append(clarabel.ZeroConeT(int(equal.sum())))
        if has_upper.any():
            blocks.append(a[has_upper])
            rhs.append(upper[has_upper])
            cones.append(clarabel.NonnegativeConeT(int(has_upper.sum())))
        if has_lower.any():
            blocks.append(-a[has_lower])
            rhs.append(-lower[has_lower])
            cones.append(clarabel.NonnegativeConeT(int(has_lower.sum())))
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = self.max_iter
        settings.tol_gap_abs = settings.tol_gap_rel = self.tolerance
        settings.tol_feas = self.tolerance
        solver = clarabel.DefaultSolver(
            sp.triu(problem.P).tocsc(),
            problem.q,
            sp.vstack(blocks, format="csc"),
            np.concatenate(rhs),
            cones,
            settings,
        )
        result = solver.solve()
        status = str(result.status).lower()
        return QPSolution(
            x=np.asarray(result.x, dtype=float),
            status="solved" if status == "solved" else status,
            objective=float(result.obj_val),
            iterations=int(result.iterations),
            solve_time_s=perf_counter() - started,
        )
