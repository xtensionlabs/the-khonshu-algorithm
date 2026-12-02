"""Global minimum-curvature racing line on a closed corridor.

Method (see ``docs/stage_c.md``): the line is a closed, periodic cubic spline
through nodes ``p_i = r_i + d_i n_i`` where ``r_i`` is the corridor reference
and ``n_i`` its left normal. Minimizing the integrated squared curvature is the
minimum-curvature formulation of Heilmeier et al. (Vehicle System Dynamics,
2020; TUMFTM ``global_racetrajectory_optimization``).

Curvature is nonlinear in ``d``. Like TUMFTM's iterative minimum-curvature
variant, we solve a *sequence* of QPs, each built from a first-order
linearization about the current line, with a trust region and a nonlinear
merit check. The result is a locally optimal minimum-curvature line, **not**
an exact nonlinear minimum-time trajectory. Speeds come from Stage B.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from time import perf_counter
from typing import Optional

import numpy as np
import scipy.sparse as sp

from ..types import Trajectory, TrajectoryPoint
from .config import StageCConfig
from .corridor import TrackCorridor
from .qp import ClarabelSolver, QPProblem, QPSolver, SolverUnavailable
from .spline import (
    chord_spacing,
    curvature_and_jacobian,
    periodic_derivative_matrices,
    spline_system_condition,
)
from .validation import (
    DensePath,
    integrated_squared_curvature,
    sample_closed_spline,
    validate_dense_path,
)


@dataclass(frozen=True)
class RacingLine:
    """Result of the global optimizer. ``valid`` implies dense verification."""

    valid: bool
    reason: str
    offsets_m: np.ndarray = field(default_factory=lambda: np.zeros(0))
    nodes_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    dense: Optional[DensePath] = None
    frame_id: str = "map"
    diagnostics: dict = field(default_factory=dict)

    def lap_trajectory(
        self,
        start_s_m: float = 0.0,
        length_m: Optional[float] = None,
        spacing_m: float = 0.5,
        timestamp_s: float = 0.0,
    ) -> Trajectory:
        """Unroll a window of the closed line as a Stage B input trajectory.

        Speeds are set to zero on purpose: Stage B must recompute them from
        this geometry, and no speed from any earlier line is carried over.
        The window may exceed one lap (it wraps) so Stage B's braking pass
        sees upcoming corners; its end is not a stop line.
        """

        if not self.valid or self.dense is None:
            return Trajectory(
                frame_id=self.frame_id,
                timestamp_s=timestamp_s,
                points=(),
                valid=False,
                emergency_stop=True,
                reason=self.reason or "racing_line_invalid",
            )
        dense = self.dense
        window = dense.length_m if length_m is None else float(length_m)
        count = int(math.floor(window / spacing_m)) + 1
        s = start_s_m + spacing_m * np.arange(count)
        wrapped = np.mod(s, dense.length_m)
        period = dense.length_m
        ext_s = np.concatenate((dense.s_m, [period]))

        def interp(values: np.ndarray) -> np.ndarray:
            return np.interp(wrapped, ext_s, np.concatenate((values, values[:1])))

        x, y, kappa = interp(dense.xy[:, 0]), interp(dense.xy[:, 1]), interp(dense.curvature_per_m)
        points = tuple(
            TrajectoryPoint(
                s_m=float(spacing_m * i),
                x=float(x[i]),
                y=float(y[i]),
                curvature_per_m=float(kappa[i]),
                target_speed_mps=0.0,
            )
            for i in range(count)
        )
        return Trajectory(
            frame_id=self.frame_id,
            timestamp_s=timestamp_s,
            points=points,
            valid=True,
            emergency_stop=False,
        )


class GlobalRacingLinePlanner:
    """Compute and verify a closed minimum-curvature racing line."""

    def __init__(self, config: StageCConfig, solver: Optional[QPSolver] = None):
        self.config = config
        self.solver = solver if solver is not None else ClarabelSolver()
        self.last_diagnostics: dict = {}

    # ------------------------------------------------------------------ API
    def plan(self, corridor: TrackCorridor) -> RacingLine:
        """Never raises for infeasible/degenerate input; returns ``valid=False``."""

        started = perf_counter()
        cfg = self.config
        diag: dict = {"algorithm": "sqp_min_curvature"}
        self.last_diagnostics = diag

        def fail(reason: str) -> RacingLine:
            diag["result"] = reason
            diag["compute_ms"] = round((perf_counter() - started) * 1000.0, 3)
            return RacingLine(False, reason, frame_id=corridor.frame_id, diagnostics=diag)

        n = corridor.node_count
        spacing = corridor.length_m / n
        if abs(spacing - cfg.node_spacing_m) > 0.5 * cfg.node_spacing_m + 1e-9:
            diag["node_spacing_m"] = spacing
        ref, normals = corridor.xy, corridor.normals
        clearance = cfg.lateral_clearance_m
        hi0 = corridor.left_m - clearance
        lo0 = -(corridor.right_m - clearance)
        room = hi0 - lo0
        if np.any(room < 0.05):
            bad = np.nonzero(room < 0.05)[0]
            diag["narrow_stations_m"] = [round(float(corridor.s_m[i]), 2) for i in bad[:10]]
            return fail("corridor_too_narrow")
        # The centerline (d=0) must be inside the corridor for the trust region
        # start; otherwise start at the nearest in-bounds offset.
        shrink_hi = np.zeros(n)
        shrink_lo = np.zeros(n)
        utilization = cfg.curvature_utilization

        baseline_nodes = ref
        baseline_dense = sample_closed_spline(baseline_nodes, cfg.dense_spacing_m)
        baseline_k2 = integrated_squared_curvature(baseline_dense)
        diag["centerline_integral_k2"] = baseline_k2
        diag["centerline_max_curvature"] = float(np.max(np.abs(baseline_dense.curvature_per_m)))

        offsets = np.zeros(n)
        total_qp_ms = 0.0
        total_iterations = 0
        last_reasons: tuple[str, ...] = ()
        for round_index in range(cfg.max_tightening_rounds + 1):
            hi = hi0 - shrink_hi
            lo = lo0 + shrink_lo
            if np.any(hi - lo < 0.02):
                diag["tightening_rounds"] = round_index
                return fail("corridor_too_narrow_after_clearance_tightening")
            try:
                offsets, info = self._sqp(
                    ref, normals, np.clip(offsets, lo, hi), lo, hi,
                    utilization * cfg.max_curvature_per_m, started, diag,
                )
            except SolverUnavailable:
                return fail("qp_solver_unavailable")
            total_qp_ms += info["qp_ms"]
            total_iterations += info["qp_iterations"]
            if info["failure"]:
                diag["tightening_rounds"] = round_index
                return fail(info["failure"])
            nodes = ref + normals * offsets[:, None]
            dense = sample_closed_spline(nodes, cfg.dense_spacing_m)
            report = validate_dense_path(dense, corridor, cfg)
            diag.update(
                sqp_iterations=info["sqp_iterations"],
                converged=info["converged"],
                qp_status=info["status"],
                qp_iterations=total_iterations,
                qp_solve_ms=round(total_qp_ms, 3),
                tightening_rounds=round_index,
                min_clearance_m=report.min_clearance_m,
                max_abs_curvature_per_m=report.max_abs_curvature_per_m,
            )
            if report.ok:
                final_k2 = integrated_squared_curvature(dense)
                diag.update(
                    result="ok",
                    racing_line_integral_k2=final_k2,
                    curvature_reduction_ratio=1.0 - final_k2 / baseline_k2 if baseline_k2 > 0 else 0.0,
                    path_length_m=dense.length_m,
                    centerline_length_m=baseline_dense.length_m,
                    compute_ms=round((perf_counter() - started) * 1000.0, 3),
                )
                return RacingLine(True, "", offsets, nodes, dense, corridor.frame_id, diag)
            last_reasons = report.reasons
            if round_index == cfg.max_tightening_rounds:
                break
            self._tighten(report, dense, nodes, shrink_hi, shrink_lo)
            if report.curvature_violation:
                utilization *= 0.9
        diag["dense_failure_reasons"] = list(last_reasons)
        return fail("dense_validation_failed")

    # ------------------------------------------------------------- internals
    @staticmethod
    def _tighten(report, dense, nodes, shrink_hi, shrink_lo) -> None:
        """Shrink bounds at nodes bracketing dense points that fail clearance."""

        n = len(nodes)
        closed = np.vstack([nodes, nodes[:1]])
        t_nodes = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))))
        node_of = np.clip(np.searchsorted(t_nodes, dense.t, side="right") - 1, 0, n - 1)
        for deficit, outside, hi_side in (
            (report.left_deficit_m, report.outside_left, True),
            (report.right_deficit_m, report.outside_right, False),
        ):
            amount = np.where(deficit > 0.0, deficit * 1.2 + 0.01, 0.0)
            amount = np.where(outside, np.maximum(amount, 0.1), amount)
            round_shrink = np.zeros(n)
            for idx in np.nonzero(amount > 0.0)[0]:
                for node in (node_of[idx], (node_of[idx] + 1) % n):
                    round_shrink[node] = max(round_shrink[node], amount[idx])
            # Deficits are measured against the already-tightened bound, so
            # shrinkage accumulates across rounds.
            (shrink_hi if hi_side else shrink_lo)[:] += round_shrink

    def _merit(self, offsets, ref, normals, kappa_limit, hbar) -> float:
        cfg = self.config
        points = ref + normals * offsets[:, None]
        h = chord_spacing(points)
        d1, d2 = periodic_derivative_matrices(h)
        kappa, _ = curvature_and_jacobian(points, normals, d1, d2)
        ds = 0.5 * (h + np.roll(h, 1))
        second = (np.roll(offsets, -1) - 2.0 * offsets + np.roll(offsets, 1)) / hbar**2
        excess = np.maximum(np.abs(kappa) - kappa_limit, 0.0)
        return float(
            np.sum(
                ds
                * (
                    cfg.curvature_weight * kappa**2
                    + cfg.offset_weight * offsets**2
                    + cfg.smoothness_weight * second**2
                    + cfg.slack_weight * excess
                )
            )
        )

    def _sqp(self, ref, normals, offsets, lo, hi, kappa_limit, started, diag):
        cfg = self.config
        n = len(ref)
        hbar = float(np.mean(chord_spacing(ref)))
        rho = cfg.trust_radius_m
        mu = cfg.damping_floor
        info = {"failure": "", "sqp_iterations": 0, "qp_ms": 0.0, "qp_iterations": 0,
                "converged": False, "status": ""}
        merit = self._merit(offsets, ref, normals, kappa_limit, hbar)
        idx = np.arange(n)
        second_diff = sp.csr_matrix(
            (np.concatenate([np.ones(n), -2.0 * np.ones(n), np.ones(n)]) / hbar**2,
             (np.tile(idx, 3), np.concatenate([(idx - 1) % n, idx, (idx + 1) % n]))),
            shape=(n, n),
        )
        slope_matrix = sp.csr_matrix(
            (np.concatenate([np.ones(n), -np.ones(n)]),
             (np.tile(idx, 2), np.concatenate([(idx + 1) % n, idx]))),
            shape=(n, n),
        )
        for iteration in range(cfg.max_sqp_iterations * 3):
            if (perf_counter() - started) * 1000.0 > cfg.maximum_compute_time_ms:
                info["failure"] = "stage_c_deadline_exceeded"
                return offsets, info
            if info["sqp_iterations"] >= cfg.max_sqp_iterations:
                break
            points = ref + normals * offsets[:, None]
            h = chord_spacing(points)
            d1, d2 = periodic_derivative_matrices(h)
            kappa, jac = curvature_and_jacobian(points, normals, d1, d2)
            if iteration == 0:
                diag["spline_system_condition"] = spline_system_condition(h)
            jac[np.abs(jac) < 1e-10 * max(np.abs(jac).max(), 1e-30)] = 0.0
            jac_s = sp.csr_matrix(jac)
            diag["jacobian_density"] = round(jac_s.nnz / (n * n), 4)
            ds = 0.5 * (h + np.roll(h, 1))
            c = kappa - jac @ offsets
            scale = 1.0 / float(np.mean(ds))
            w = sp.diags(ds * cfg.curvature_weight)
            p_dd = 2.0 * (jac_s.T @ w @ jac_s)
            p_dd = p_dd + 2.0 * sp.diags((cfg.offset_weight + mu) * ds)
            # Proximal (Levenberg-Marquardt) term mu*|d - d_k|^2 equals
            # mu*|d|^2 - 2*mu*d_k.d + const; the offset term above keeps only
            # the quadratic part, so the linear part is added to q below.
            p_dd = p_dd + 2.0 * cfg.smoothness_weight * (second_diff.T @ sp.diags(ds) @ second_diff)
            q_d = 2.0 * (jac_s.T @ (ds * cfg.curvature_weight * c))
            q_d = q_d - 2.0 * mu * ds * offsets
            p_ss = sp.diags(2e-6 * ds)
            q_s = cfg.slack_weight * ds
            big_p = sp.block_diag([p_dd, p_ss], format="csc") * scale
            q = np.concatenate([q_d, q_s]) * scale
            identity = sp.identity(n, format="csr")
            bounds_a = sp.block_diag([identity, identity], format="csr")
            d_lo = np.maximum(lo, offsets - rho)
            d_hi = np.minimum(hi, offsets + rho)
            curv_up = sp.hstack([jac_s, -identity], format="csr")
            curv_dn = sp.hstack([jac_s, identity], format="csr")
            slope_a = sp.hstack([slope_matrix, sp.csr_matrix((n, n))], format="csr")
            a = sp.vstack([bounds_a, curv_up, curv_dn, slope_a], format="csc")
            inf = np.inf
            lower = np.concatenate(
                [d_lo, np.zeros(n), -inf * np.ones(n), -kappa_limit - c, -cfg.max_offset_slope * h]
            )
            upper = np.concatenate(
                [d_hi, inf * np.ones(n), kappa_limit - c, inf * np.ones(n), cfg.max_offset_slope * h]
            )
            solution = self.solver.solve(
                QPProblem(big_p, q, a, lower, upper),
                warm_start=np.concatenate([offsets, np.zeros(n)]),
            )
            info["qp_ms"] += solution.solve_time_s * 1000.0
            info["qp_iterations"] += solution.iterations
            info["status"] = solution.status
            if not solution.solved:
                info["failure"] = f"qp_{solution.status.replace(' ', '_')}"
                return offsets, info
            candidate = np.clip(solution.x[:n], lo, hi)
            candidate_merit = self._merit(candidate, ref, normals, kappa_limit, hbar)
            diag.setdefault("sqp_trace", []).append(
                (mu, merit, candidate_merit,
                 float(np.max(np.abs(candidate - offsets))))
            )
            if candidate_merit > merit * (1.0 + 1e-9) + 1e-14:
                # The linearization overshoots: damp the step (LM) and retry.
                mu = max(mu * 10.0, 10.0 * cfg.damping_floor)
                if mu > cfg.damping_ceiling:
                    info["converged"] = True
                    break
                continue
            mu = max(mu / 5.0, cfg.damping_floor)
            step = float(np.max(np.abs(candidate - offsets)))
            relative_gain = (merit - candidate_merit) / max(merit, 1e-30)
            offsets, merit = candidate, candidate_merit
            info["sqp_iterations"] += 1
            if step < cfg.convergence_tolerance_m or relative_gain < cfg.relative_gain_tolerance:
                info["converged"] = True
                break
        return offsets, info
