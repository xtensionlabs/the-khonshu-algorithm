"""Deterministic offline tests for the Stage C reactive MPPI layer."""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

from khonshu import (
    GGEnvelope,
    StageBConfig,
    StageBPlanner,
    Trajectory,
    TrajectoryPoint,
    VehicleState,
)
from khonshu.scenarios import closed_track_cones
from khonshu.stage_c import (
    MPPIConfig,
    MPPIPlanner,
    MPPIResult,
    ReferenceLine,
    StageCConfig,
    StageCPlanner,
    build_corridor,
    build_track_map,
)
from khonshu.stage_c.ros_adapter import StageCAdapter


def stadium(straight=40.0, radius=12.0, step=0.1):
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


@pytest.fixture(scope="module")
def world():
    cones = closed_track_cones(stadium(), 2.0, 3.0)
    corridor = build_corridor(build_track_map(cones))
    envelope = GGEnvelope((0.0, 30.0), (10.0, 10.0), (4.0, 4.0), (8.0, 8.0))
    stage_b = StageBPlanner(StageBConfig(envelope, 12.0, 0.8, maximum_cycle_time_ms=60000.0))
    planner = StageCPlanner(StageCConfig(max_curvature_per_m=0.3), stage_b)
    line = planner.update_map(corridor)
    assert line.valid, line.reason
    heading = line.dense.heading_rad[0]
    start = VehicleState(float(line.dense.xy[0, 0]), float(line.dense.xy[0, 1]),
                         float(heading), 3.0, 0.0)
    profile = planner.plan(start)
    assert profile.source == "racing_line"
    reference = ReferenceLine.from_racing_line(line, corridor, profile)
    boundary = np.vstack([corridor.left_boundary_xy, corridor.right_boundary_xy])
    return dict(corridor=corridor, line=line, planner=planner, stage_b=stage_b,
                profile=profile, reference=reference, boundary=boundary, start=start)


def make_config(**overrides):
    base = dict(
        wheelbase_m=1.6, max_steer_rad=0.5, max_steer_rate_rad_s=2.0,
        max_accel_mps2=3.0, max_decel_mps2=6.0, max_speed_mps=12.0,
        max_lateral_accel_mps2=10.0, samples=256, horizon_s=2.0, dt_s=0.05,
        enforce_deadline=False,
    )
    base.update(overrides)
    return MPPIConfig(**base)


def step_vehicle(x, y, psi, v, steer, controls, cfg):
    accel, rate = controls
    steer = float(np.clip(steer + rate * cfg.dt_s, -cfg.max_steer_rad, cfg.max_steer_rad))
    v = float(np.clip(v + accel * cfg.dt_s, 0.0, cfg.max_speed_mps))
    x += v * math.cos(psi) * cfg.dt_s
    y += v * math.sin(psi) * cfg.dt_s
    psi += v * math.tan(steer) / cfg.wheelbase_m * cfg.dt_s
    return x, y, psi, v, steer


def lateral_error(reference, x, y):
    j = int(np.argmin(np.linalg.norm(reference.xy - [x, y], axis=1)))
    dx, dy = x - reference.xy[j, 0], y - reference.xy[j, 1]
    h = reference.heading_rad[j]
    return -dx * math.sin(h) + dy * math.cos(h)


def rect_clearance(x, y, psi, cone, cfg):
    c, s = math.cos(psi), math.sin(psi)
    rel = np.asarray(cone) - [x, y]
    along, lateral = rel[0] * c + rel[1] * s, -rel[0] * s + rel[1] * c
    return math.hypot(max(abs(along) - cfg.vehicle_length_m / 2, 0.0),
                      max(abs(lateral) - cfg.vehicle_width_m / 2, 0.0)) - cfg.cone_radius_m


# ----------------------------------------------------------- reference
def test_reference_built_from_verified_line_and_stage_b_profile(world):
    ref = world["reference"]
    assert ref.speed_mps.min() >= 0.0 and ref.speed_mps.max() > 6.0
    assert np.all(ref.left_room_m > 0.0) and np.all(ref.right_room_m > 0.0)
    # Room on both sides adds up to the ~4 m track at every node.
    assert np.allclose(ref.left_room_m + ref.right_room_m, 4.0, atol=0.3)


def test_reference_rejects_unverified_inputs(world):
    from khonshu.stage_c.racing_line import RacingLine

    bad_line = RacingLine(False, "x")
    with pytest.raises(ValueError):
        ReferenceLine.from_racing_line(bad_line, world["corridor"], world["profile"])
    stopped = dataclasses.replace(world["profile"], source="stop")
    with pytest.raises(ValueError):
        ReferenceLine.from_racing_line(world["line"], world["corridor"], stopped)


def test_config_requires_explicit_positive_vehicle_limits():
    with pytest.raises(ValueError):
        make_config(wheelbase_m=0.0)
    with pytest.raises(ValueError):
        make_config(samples=4)
    with pytest.raises(TypeError):
        MPPIConfig()  # no guessed vehicle defaults


# ------------------------------------------------------------ determinism
def run_cycles(world, cfg, count, obstacles=None, start=None, steer=0.0):
    ref = world["reference"]
    cones = world["boundary"] if obstacles is None else np.vstack([world["boundary"], obstacles])
    planner = MPPIPlanner(cfg)
    state = start or world["start"]
    x, y, psi, v = state.x, state.y, state.yaw_rad, state.speed_mps
    log = []
    for k in range(count):
        result = planner.plan(VehicleState(x, y, psi, v, k * cfg.dt_s), steer, ref, cones)
        log.append((result, (x, y, psi, v)))
        control = result.controls[0] if result.valid else (-cfg.max_decel_mps2, 0.0)
        x, y, psi, v, steer = step_vehicle(x, y, psi, v, steer, control, cfg)
    return log


def test_same_seed_gives_identical_plans_and_different_seed_differs(world):
    cfg = make_config()
    first = run_cycles(world, cfg, 5)
    second = run_cycles(world, cfg, 5)
    other = run_cycles(world, make_config(seed=7), 5)
    for (a, _), (b, _) in zip(first, second):
        assert np.array_equal(a.controls, b.controls)
        assert np.array_equal(a.states, b.states)
    assert not np.array_equal(first[0][0].controls, other[0][0].controls)


# --------------------------------------------------------------- behavior
def test_tracks_the_global_line_inside_the_corridor(world):
    cfg = make_config()
    log = run_cycles(world, cfg, 160)
    assert all(result.valid for result, _ in log), [r.reason for r, _ in log if not r.valid][:3]
    errors = [abs(lateral_error(world["reference"], x, y)) for _, (x, y, _, _) in log]
    speeds = [state[3] for _, state in log]
    assert max(errors) < 1.0
    assert np.mean(speeds) > 4.0  # it makes progress, not just standing still
    for result, _ in log:
        assert result.diagnostics["max_boundary_violation_m"] <= 1e-9
        assert result.diagnostics["min_footprint_clearance_m"] >= cfg.clearance_margin_m


def test_avoids_an_unexpected_cone_on_the_line(world):
    ref = world["reference"]
    room = np.maximum(ref.left_room_m, ref.right_room_m)
    # Pick a station with plenty of room, then start 15 m upstream of it.
    j = int(np.argmax(room[: len(room) // 3] + (np.arange(len(room) // 3) > 40) * 10.0))
    back = int(15.0 / ref.spacing_m)
    i = (j - back) % len(ref.xy)
    obstacle = ref.xy[j].copy()
    cfg = make_config()
    state = VehicleState(float(ref.xy[i, 0]), float(ref.xy[i, 1]),
                         float(ref.heading_rad[i]), 4.0, 0.0)
    log = run_cycles(world, cfg, 120, obstacles=obstacle[None], start=state)
    valid = [r for r, _ in log if r.valid]
    assert len(valid) == len(log), [r.reason for r, _ in log if not r.valid][:3]
    clearances = [rect_clearance(x, y, psi, obstacle, cfg) for _, (x, y, psi, _) in log]
    assert min(clearances) >= 0.0  # never touches the cone
    deviations = [abs(lateral_error(ref, x, y)) for _, (x, y, _, _) in log]
    assert max(deviations) > 0.3  # it actually steered around it


def test_recovers_from_a_lateral_and_heading_disturbance(world):
    ref = world["reference"]
    i = 20
    h = ref.heading_rad[i]
    side = np.array([-math.sin(h), math.cos(h)])
    start_xy = ref.xy[i] + 0.5 * side
    state = VehicleState(float(start_xy[0]), float(start_xy[1]), float(h + 0.15), 4.0, 0.0)
    cfg = make_config()
    log = run_cycles(world, cfg, 100, start=state)
    errors = [abs(lateral_error(ref, x, y)) for _, (x, y, _, _) in log]
    assert all(r.valid for r, _ in log)
    assert np.mean(errors[-20:]) < np.mean(errors[:5])


def test_no_safe_rollout_is_reported_not_published(world):
    """A wall across the track 5 m ahead at 10 m/s cannot be stopped for."""

    ref = world["reference"]
    i = 10
    h = ref.heading_rad[i]
    forward = np.array([math.cos(h), math.sin(h)])
    side = np.array([-math.sin(h), math.cos(h)])
    wall = np.array([ref.xy[i] + 6.0 * forward + k * 0.4 * side for k in range(-8, 9)])
    cfg = make_config(max_speed_mps=12.0)
    planner = MPPIPlanner(cfg)
    state = VehicleState(float(ref.xy[i, 0]), float(ref.xy[i, 1]), float(h), 10.0, 0.0)
    result = planner.plan(state, 0.0, ref, np.vstack([world["boundary"], wall]))
    assert not result.valid
    assert result.reason in {"mppi_cone_clearance_below_margin", "mppi_track_boundary_violation"}
    assert len(result.states) == 0 and len(result.controls) == 0
    assert not result.geometry_trajectory().valid


def test_deadline_expiry_is_reported(world):
    cfg = make_config(enforce_deadline=True, maximum_cycle_time_ms=1e-3)
    result = run_cycles(world, cfg, 1)[0][0]
    assert not result.valid and result.reason == "mppi_deadline_exceeded"
    assert result.diagnostics["compute_ms"] > 1e-3


# ------------------------------------------------------- Stage B chaining
def test_local_geometry_is_reprofiled_by_stage_b(world):
    cfg = make_config()
    log = run_cycles(world, cfg, 30)
    result = log[-1][0]
    assert result.valid
    geometry = result.geometry_trajectory(spacing_m=0.25)
    assert geometry.valid and all(p.target_speed_mps == 0.0 for p in geometry.points)
    speed = log[-1][1][3]
    profiled = world["stage_b"].plan(geometry, speed)
    assert profiled.valid, profiled.reason
    speeds = np.array([p.target_speed_mps for p in profiled.points])
    assert np.isfinite(speeds).all() and speeds.max() > 0.0
    assert [(p.x, p.y) for p in profiled.points] == [(p.x, p.y) for p in geometry.points]


def test_local_geometry_curvature_uses_rollout_heading():
    distance = np.linspace(0.0, 6.0, 121)
    radius = 8.0
    heading = distance / radius
    x = radius * np.sin(heading)
    y = radius * (1.0 - np.cos(heading))
    # Small integration noise in XY should not become a large curvature spike
    # after resampling and differentiating the short local path twice.
    y += 0.003 * np.sin(2.0 * math.pi * distance / 0.4)
    states = np.column_stack(
        (x, y, heading, np.full_like(distance, 3.0), np.zeros_like(distance))
    )
    result = MPPIResult(valid=True, reason="", states=states)

    geometry = result.geometry_trajectory(spacing_m=0.25)

    assert geometry.valid
    curvature = np.asarray([point.curvature_per_m for point in geometry.points])
    assert np.allclose(curvature, 1.0 / radius, atol=1e-2)


def test_invalid_mppi_cycle_falls_back_to_verified_global_profile():
    global_trajectory = Trajectory(
        "map",
        0.0,
        (
            TrajectoryPoint(0.0, 0.0, 0.0, 0.0, 4.0),
            TrajectoryPoint(1.0, 1.0, 0.0, 0.0, 4.5),
        ),
        valid=True,
        emergency_stop=False,
    )

    class RejectedMPPI:
        _index = 95

        @staticmethod
        def plan(*_args, **_kwargs):
            return SimpleNamespace(
                valid=False,
                reason="mppi_cone_clearance_below_margin",
                diagnostics={"samples": 256},
            )

    adapter = object.__new__(StageCAdapter)
    adapter.mppi = RejectedMPPI()
    count = 100
    angles = np.arange(count) * (2.0 * np.pi / count)
    radius = count * 0.5 / (2.0 * np.pi)
    adapter.reference = SimpleNamespace(
        xy=np.column_stack((radius * np.cos(angles), radius * np.sin(angles))),
        heading_rad=angles + np.pi / 2.0,
        speed_mps=np.linspace(4.0, 8.0, count),
        spacing_m=0.5,
    )
    adapter.fallback_preview_length_m = 12.0
    adapter.global_result = SimpleNamespace(trajectory=global_trajectory)

    result = adapter.plan(VehicleState(0.0, 0.0, 0.0, 4.0, 0.0), 0.0, [])

    assert result.trajectory is not global_trajectory
    assert len(result.trajectory.points) == 25
    assert result.trajectory.points[0].x == pytest.approx(
        adapter.reference.xy[95, 0]
    )
    assert result.trajectory.points[0].target_speed_mps == pytest.approx(
        adapter.reference.speed_mps[95]
    )
    assert result.trajectory.points[-1].s_m == pytest.approx(12.0, abs=0.06)
    assert result.diagnostics["fallback_start_index"] == 95
    assert np.all(np.diff([point.s_m for point in result.trajectory.points]) > 0.0)
    assert result.diagnostics["mode"] == "global_fallback"
    assert result.diagnostics["fallback_reason"] == "mppi_cone_clearance_below_margin"

    recovery = adapter.verified_global_fallback(
        VehicleState(0.0, 0.0, 0.0, 4.0, 0.0),
        "stage_a_no_connected_forward_route",
    )
    assert recovery.diagnostics["mode"] == "global_fallback"
    assert recovery.diagnostics["fallback_reason"] == (
        "stage_a_no_connected_forward_route"
    )
    assert len(recovery.trajectory.points) == 25


def test_short_mppi_preview_falls_back_before_follower_runs_out_of_path():
    class ShortMPPI:
        _index = 95

        @staticmethod
        def plan(*_args, **_kwargs):
            distance = np.arange(0.0, 2.0, 0.05)
            states = np.column_stack(
                (
                    distance,
                    np.zeros_like(distance),
                    np.zeros_like(distance),
                    np.full_like(distance, 3.0),
                    np.zeros_like(distance),
                )
            )
            return MPPIResult(valid=True, reason="", states=states)

    adapter = object.__new__(StageCAdapter)
    adapter.mppi = ShortMPPI()
    count = 100
    angles = np.arange(count) * (2.0 * np.pi / count)
    radius = count * 0.5 / (2.0 * np.pi)
    adapter.reference = SimpleNamespace(
        xy=np.column_stack((radius * np.cos(angles), radius * np.sin(angles))),
        heading_rad=angles + np.pi / 2.0,
        speed_mps=np.full(count, 3.0),
        spacing_m=0.5,
    )
    adapter.fallback_preview_length_m = 12.0
    adapter.minimum_local_preview_m = 3.0

    result = adapter.plan(VehicleState(0.0, 0.0, 0.0, 3.0, 0.0), 0.0, [])

    assert result.diagnostics["mode"] == "global_fallback"
    assert result.diagnostics["fallback_reason"].startswith(
        "local_preview_too_short:"
    )
    assert result.diagnostics["local_geometry_length_m"] < 3.0
    assert result.trajectory.points[-1].s_m == pytest.approx(12.0, abs=0.06)
