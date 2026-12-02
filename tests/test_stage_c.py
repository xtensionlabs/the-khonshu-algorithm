"""Offline Stage C tests: corridor contract, global racing line, Stage B chain."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from khonshu import (
    ConeColor,
    GGEnvelope,
    StageBConfig,
    StageBPlanner,
    VehicleState,
)
from khonshu.scenarios import closed_track_cones
from khonshu.stage_c import (
    CorridorError,
    StageCConfig,
    TrackCorridor,
    build_corridor,
    build_track_map,
)
from khonshu.stage_c.pipeline import StageCPlanner
from khonshu.stage_c.qp import QPSolution, SolverUnavailable
from khonshu.stage_c.racing_line import GlobalRacingLinePlanner
from khonshu.stage_c.spline import (
    chord_spacing,
    curvature_and_jacobian,
    periodic_derivative_matrices,
)
from khonshu.stage_c.validation import rectangle_distance, sample_closed_spline


# ----------------------------------------------------------------- fixtures
def circle_centerline(radius=15.0, count=720, clockwise=False):
    theta = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    if clockwise:
        theta = -theta
    return radius * np.stack([np.cos(theta), np.sin(theta)], axis=1)


def stadium_centerline(straight=40.0, radius=12.0, step=0.1):
    """Counter-clockwise stadium: two straights joined by semicircles."""

    pts = []
    for x in np.arange(-straight / 2, straight / 2, step):
        pts.append((x, -radius))
    for a in np.arange(-math.pi / 2, math.pi / 2, step / radius):
        pts.append((straight / 2 + radius * math.cos(a), radius * math.sin(a)))
    for x in np.arange(straight / 2, -straight / 2, -step):
        pts.append((x, radius))
    for a in np.arange(math.pi / 2, 3 * math.pi / 2, step / radius):
        pts.append((-straight / 2 + radius * math.cos(a), radius * math.sin(a)))
    return np.asarray(pts)


def make_corridor(centerline, half_width=2.0, spacing=3.0, node_spacing=1.0):
    cones = closed_track_cones(centerline, half_width, spacing)
    return build_corridor(build_track_map(cones), node_spacing)


def config(**overrides):
    return StageCConfig(max_curvature_per_m=0.3, **overrides)


@pytest.fixture(scope="module")
def circle_corridor():
    return make_corridor(circle_centerline())


@pytest.fixture(scope="module")
def stadium_corridor():
    return make_corridor(stadium_centerline())


@pytest.fixture(scope="module")
def stadium_line(stadium_corridor):
    return GlobalRacingLinePlanner(config()).plan(stadium_corridor)


def stage_b_planner(maximum_speed=12.0):
    envelope = GGEnvelope(
        speed_mps=(0.0, 30.0),
        max_lateral_accel_mps2=(10.0, 10.0),
        max_drive_accel_mps2=(4.0, 4.0),
        max_braking_decel_mps2=(8.0, 8.0),
    )
    return StageBPlanner(
        StageBConfig(
            envelope=envelope,
            maximum_speed_mps=maximum_speed,
            safety_factor=0.8,
            maximum_cycle_time_ms=60000.0,
        )
    )


# ------------------------------------------------- corridor / map contract
def test_corridor_is_closed_centered_and_validated(circle_corridor):
    corridor = circle_corridor
    assert corridor.closed
    assert abs(corridor.length_m - 2 * math.pi * 15.0) < 0.5
    assert np.all(np.diff(corridor.s_m) > 0.0)
    spacing = corridor.length_m / corridor.node_count
    assert abs(spacing - 1.0) < 0.05
    # widths ~ 2 m each side (polyline sag allows a few cm) and a centered line
    assert np.allclose(corridor.left_m, 2.0, atol=0.12)
    assert np.allclose(corridor.right_m, 2.0, atol=0.12)
    radii = np.linalg.norm(corridor.xy, axis=1)
    assert np.allclose(radii, 15.0, atol=0.12)


def test_clockwise_track_gets_consistent_left_right_rings():
    corridor = make_corridor(circle_centerline(clockwise=True))
    assert np.allclose(corridor.left_m, 2.0, atol=0.12)
    # driving clockwise: left boundary is the OUTER ring
    left_radius = np.linalg.norm(corridor.left_boundary_xy, axis=1).mean()
    assert left_radius > 16.5


def test_open_chain_is_rejected_by_the_loop_closure_gate():
    cones = [
        c for c in closed_track_cones(circle_centerline(), 2.0, 3.0)
        if not (c.color is ConeColor.BLUE and c.x > 10.0 and abs(c.y) < 8.0)
    ]
    with pytest.raises(CorridorError):
        build_track_map(cones)


def test_map_needs_both_boundary_colors():
    cones = [c for c in closed_track_cones(circle_centerline(), 2.0, 3.0)
             if c.color is ConeColor.BLUE]
    with pytest.raises(CorridorError):
        build_track_map(cones)


def test_inconsistent_or_malformed_corridors_are_rejected(circle_corridor):
    c = circle_corridor
    base = dict(
        s_m=c.s_m, xy=c.xy, left_m=c.left_m, right_m=c.right_m, length_m=c.length_m,
        left_boundary_xy=c.left_boundary_xy, right_boundary_xy=c.right_boundary_xy,
    )
    bad_width = dict(base, left_m=c.left_m + 0.5)  # no longer matches boundary ring
    with pytest.raises(CorridorError):
        TrackCorridor(**bad_width)
    nan_xy = c.xy.copy()
    nan_xy[3, 0] = np.nan
    with pytest.raises(CorridorError):
        TrackCorridor(**dict(base, xy=nan_xy))
    with pytest.raises(CorridorError):
        TrackCorridor(**dict(base, s_m=c.s_m[::-1]))
    with pytest.raises(CorridorError):
        TrackCorridor(**dict(base, left_m=-c.left_m))
    with pytest.raises(CorridorError):
        TrackCorridor(**base, closed=False)


# ------------------------------------------------------------------ spline
def test_periodic_operators_match_scipy_and_jacobian_matches_finite_difference():
    theta = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    radius = 10.0 + np.cos(3 * theta)
    points = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1)
    h = chord_spacing(points)
    t = np.concatenate(([0.0], np.cumsum(h)))
    d1, d2 = periodic_derivative_matrices(h)
    spline = CubicSpline(t, np.vstack([points, points[:1]]), bc_type="periodic")
    assert np.allclose(d1 @ points, spline(t[:-1], 1), atol=1e-10)
    assert np.allclose(d2 @ points, spline(t[:-1], 2), atol=1e-10)

    tangent = np.roll(points, -1, 0) - np.roll(points, 1, 0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normals = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    kappa, jac = curvature_and_jacobian(points, normals, d1, d2)
    delta = np.random.default_rng(1).normal(size=len(points)) * 1e-6
    shifted, _ = curvature_and_jacobian(points + normals * delta[:, None], normals, d1, d2)
    assert np.allclose(shifted - kappa, jac @ delta, atol=1e-9)


# --------------------------------------------------- racing line / QP behavior
def test_circle_line_moves_to_outside_and_reduces_curvature(circle_corridor):
    planner = GlobalRacingLinePlanner(config())
    line = planner.plan(circle_corridor)
    assert line.valid, line.reason
    # CCW circle: left ring is inner, so the outer (right) side is negative d.
    assert line.offsets_m.mean() < -0.6
    d = line.diagnostics
    # Constant radius: minimum curvature -> largest feasible radius.
    expected_ratio = 15.0 / (15.0 + 0.9)
    assert d["racing_line_integral_k2"] / d["centerline_integral_k2"] < expected_ratio**1.0 + 0.02
    assert d["curvature_reduction_ratio"] > 0.05
    assert d["qp_status"] == "solved"
    assert d["min_clearance_m"] >= 0.2 - 1e-6


def test_stadium_line_flattens_corners_without_a_large_detour(stadium_corridor, stadium_line):
    d = stadium_line.diagnostics
    assert stadium_line.valid, stadium_line.reason
    assert d["curvature_reduction_ratio"] > 0.15
    # Minimum curvature trades length for gentler arcs, so it need not be
    # shorter than the centerline; it must not be a large detour.
    assert abs(d["path_length_m"] / d["centerline_length_m"] - 1.0) < 0.05
    assert d["max_abs_curvature_per_m"] <= 0.3
    # The line must use the width: offsets reach the bound region somewhere.
    assert np.max(np.abs(stadium_line.offsets_m)) > 0.6


def test_planning_is_deterministic(stadium_corridor, stadium_line):
    again = GlobalRacingLinePlanner(config()).plan(stadium_corridor)
    assert np.array_equal(again.offsets_m, stadium_line.offsets_m)


def test_line_is_closed_and_c2_continuous(stadium_line):
    dense = stadium_line.dense
    assert dense.seam_position_gap_m < 1e-6
    assert dense.seam_heading_gap_rad < 1e-6
    assert dense.seam_curvature_gap_per_m < 1e-3
    # No jump across the seam compared with the typical neighbor step.
    xy = np.vstack([dense.xy, dense.xy[:1]])
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    assert steps.max() < 1.5 * dense.length_m / len(dense.xy)
    kappa = dense.curvature_per_m
    assert abs(kappa[0] - kappa[-1]) < 0.02


def test_dense_footprint_clearance_is_independently_verified(stadium_corridor, stadium_line):
    """Re-check with a finer, independent pose sampling (0.02 m)."""

    cfg = config()
    fine = sample_closed_spline(stadium_line.nodes_xy, 0.02)
    cones = np.vstack([stadium_corridor.left_boundary_xy, stadium_corridor.right_boundary_xy])
    distance = rectangle_distance(fine, cones, cfg).min() - cfg.cone_radius_m
    assert distance >= cfg.clearance_margin_m - 0.02
    # every sampled footprint stays inside the outer ring
    from khonshu.stage_c.validation import footprint_points, points_in_ring

    outer = stadium_corridor.right_boundary_xy  # CCW: right ring is outer
    inner = stadium_corridor.left_boundary_xy
    samples = footprint_points(fine, cfg)
    assert points_in_ring(samples, outer).all()
    assert not points_in_ring(samples, inner).any()


def test_larger_margin_never_reduces_clearance(stadium_corridor, stadium_line):
    wide = GlobalRacingLinePlanner(config(clearance_margin_m=0.4)).plan(stadium_corridor)
    assert wide.valid
    assert wide.diagnostics["min_clearance_m"] >= 0.4 - 1e-6
    assert wide.diagnostics["min_clearance_m"] > stadium_line.diagnostics["min_clearance_m"]
    # less room -> cannot beat the less constrained line's curvature
    assert (
        wide.diagnostics["racing_line_integral_k2"]
        >= stadium_line.diagnostics["racing_line_integral_k2"] - 1e-6
    )


# ----------------------------------------------------- failure / infeasibility
def test_corridor_too_narrow_fails_closed():
    corridor = make_corridor(circle_centerline(), half_width=1.0)
    line = GlobalRacingLinePlanner(config()).plan(corridor)
    assert not line.valid
    assert line.reason == "corridor_too_narrow"
    assert line.dense is None
    assert line.lap_trajectory().emergency_stop


def test_impossible_curvature_limit_is_never_published(circle_corridor):
    # A 15 m circle needs |kappa| >= 1/15 even on its outermost line (~1/16.4)
    line = GlobalRacingLinePlanner(config().__class__(max_curvature_per_m=0.01)).plan(
        circle_corridor
    )
    assert not line.valid
    assert line.reason == "dense_validation_failed"
    assert "curvature_limit_exceeded" in line.diagnostics["dense_failure_reasons"]


class FailingSolver:
    def __init__(self, status):
        self.status = status

    def solve(self, problem, warm_start=None):
        return QPSolution(None, self.status, float("nan"), 0, 0.0)


class UnavailableSolver:
    def solve(self, problem, warm_start=None):
        raise SolverUnavailable("not installed")


class WallHuggingSolver:
    """Returns offsets 0.6 m past the allowed bound on every node."""

    def solve(self, problem, warm_start=None):
        n = len(problem.q) // 2
        x = np.concatenate([np.full(n, -2.5), np.zeros(n)])
        return QPSolution(x, "solved", 0.0, 1, 0.0)


@pytest.mark.parametrize(
    "solver, reason",
    [
        (FailingSolver("primal infeasible"), "qp_primal_infeasible"),
        (FailingSolver("solved inaccurate"), "qp_solved_inaccurate"),
        (UnavailableSolver(), "qp_solver_unavailable"),
    ],
)
def test_solver_failures_produce_no_path(circle_corridor, solver, reason):
    line = GlobalRacingLinePlanner(config(), solver).plan(circle_corridor)
    assert not line.valid
    assert line.reason == reason
    assert len(line.nodes_xy) == 0


def test_post_fit_collision_check_blocks_an_unsafe_solution(circle_corridor):
    """A solver that ignores the bounds must be caught by dense validation."""

    line = GlobalRacingLinePlanner(config(), WallHuggingSolver()).plan(circle_corridor)
    assert not line.valid
    assert line.reason in {"dense_validation_failed", "corridor_too_narrow_after_clearance_tightening"}
    assert line.dense is None


def test_deadline_expiry_fails_closed(circle_corridor):
    line = GlobalRacingLinePlanner(config(maximum_compute_time_ms=1e-6)).plan(circle_corridor)
    assert not line.valid
    assert line.reason == "stage_c_deadline_exceeded"


# -------------------------------------------------------------- Stage B chain
def vehicle_on(line, index, speed, yaw_offset=0.0, lateral=0.0):
    d = line.dense
    heading = float(d.heading_rad[index])
    normal = np.array([-math.sin(heading), math.cos(heading)])
    pos = d.xy[index] + lateral * normal
    return VehicleState(float(pos[0]), float(pos[1]), heading + yaw_offset, speed, 5.0)


def test_lap_geometry_carries_no_speeds_so_stage_b_must_recompute(stadium_line):
    geometry = stadium_line.lap_trajectory(spacing_m=0.5)
    assert geometry.valid
    assert all(p.target_speed_mps == 0.0 for p in geometry.points)


def test_stage_c_feeds_stage_b_and_returns_a_fresh_profile(stadium_line):
    stage_b = stage_b_planner()
    planner = StageCPlanner(config(), stage_b)
    planner.racing_line = stadium_line
    result = planner.plan(vehicle_on(stadium_line, 100, 3.0))
    assert result.source == "racing_line"
    speeds = np.array([p.target_speed_mps for p in result.trajectory.points])
    assert np.isfinite(speeds).all() and speeds.max() > 3.0
    # Stage B's own diagnostics prove it ran on this geometry.
    assert result.diagnostics["result"] == "ok"
    assert result.diagnostics["points"] == len(result.trajectory.points)
    # Speed is slower in the corners than on the straights (curvature-driven).
    kappa = np.abs([p.curvature_per_m for p in result.trajectory.points])
    assert speeds[kappa > 0.06].mean() < speeds[kappa < 0.01].mean()
    # Geometry is the verified racing line (starts on it).
    first = result.trajectory.points[0]
    assert np.min(np.linalg.norm(stadium_line.dense.xy - [first.x, first.y], axis=1)) < 0.06


def test_a_changed_line_gets_a_changed_profile(stadium_corridor, stadium_line):
    """Stage B must recompute for new geometry: a narrower clearance line differs."""

    other = GlobalRacingLinePlanner(config(clearance_margin_m=0.5)).plan(stadium_corridor)
    assert other.valid
    planner = StageCPlanner(config(), stage_b_planner())
    state = vehicle_on(stadium_line, 100, 3.0)
    planner.racing_line = stadium_line
    first = planner.plan(state)
    planner.racing_line = other
    second = planner.plan(vehicle_on(other, 100, 3.0))
    assert first.source == second.source == "racing_line"
    a = np.array([p.target_speed_mps for p in first.trajectory.points])
    b = np.array([p.target_speed_mps for p in second.trajectory.points])
    n = min(len(a), len(b))
    assert not np.allclose(a[:n], b[:n], atol=1e-3)


def test_chain_stops_explicitly_instead_of_falling_back(stadium_line):
    planner = StageCPlanner(config(), stage_b_planner(maximum_speed=12.0))
    # no line yet
    assert planner.plan(vehicle_on(stadium_line, 10, 1.0)).reason == "no_valid_racing_line"
    planner.racing_line = stadium_line
    far = planner.plan(vehicle_on(stadium_line, 10, 1.0, lateral=3.0))
    assert far.source == "stop" and far.reason == "vehicle_far_from_racing_line"
    wrong_way = planner.plan(vehicle_on(stadium_line, 10, 1.0, yaw_offset=math.pi))
    assert wrong_way.reason == "vehicle_heading_opposes_racing_line"
    too_fast = planner.plan(vehicle_on(stadium_line, 10, 40.0))
    assert too_fast.source == "stop"
    assert too_fast.reason == "initial_speed_exceeds_vehicle_limit"
    assert not too_fast.trajectory.valid and not too_fast.trajectory.points


def test_invalid_line_propagates_its_reason_to_the_caller(circle_corridor):
    planner = StageCPlanner(config(), stage_b_planner(), solver=FailingSolver("primal infeasible"))
    assert not planner.update_map(circle_corridor).valid
    state = VehicleState(15.0, 0.0, math.pi / 2, 1.0, 0.0)
    result = planner.plan(state)
    assert result.source == "stop"
    assert result.reason == "qp_primal_infeasible"


# ------------------------------------------------------------ solver adapters
@pytest.mark.parametrize("make_solver", ["clarabel", "osqp"])
def test_solver_adapters_agree_on_a_known_qp(make_solver):
    """min 0.5|x|^2 - [3, 1].x  s.t.  x0 + x1 = 1 (equality), 0 <= x0 <= 0.8, x1 >= -5."""

    import scipy.sparse as sp
    from khonshu.stage_c.qp import ClarabelSolver, OSQPSolver, QPProblem

    solver = ClarabelSolver() if make_solver == "clarabel" else OSQPSolver(1e-9, 1e-9)
    problem = QPProblem(
        P=sp.identity(2, format="csc"),
        q=np.array([-3.0, -1.0]),
        A=sp.csc_matrix(np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])),
        lower=np.array([1.0, 0.0, -5.0]),
        upper=np.array([1.0, 0.8, np.inf]),
    )
    try:
        solution = solver.solve(problem)
    except SolverUnavailable:
        pytest.skip(f"{make_solver} not installed")
    assert solution.solved
    # x0 is pushed to its 0.8 bound by the linear term; the equality gives x1 = 0.2.
    assert np.allclose(solution.x, [0.8, 0.2], atol=1e-5)
