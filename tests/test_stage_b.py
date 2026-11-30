from khonshu import (
    GGEnvelope,
    StageBConfig,
    StageBPlanner,
    Trajectory,
    TrajectoryPoint,
)


def _config(maximum_speed_mps=6.0):
    envelope = GGEnvelope(
        speed_mps=(0.0, 10.0),
        max_lateral_accel_mps2=(4.0, 4.0),
        max_drive_accel_mps2=(2.0, 2.0),
        max_braking_decel_mps2=(3.0, 3.0),
    )
    return StageBConfig(
        envelope=envelope,
        maximum_speed_mps=maximum_speed_mps,
        safety_factor=1.0,
        maximum_cycle_time_ms=1000.0,
    )


def _trajectory(curvatures, step_m=1.0, speeds=None):
    speeds = speeds or [1.0] * len(curvatures)
    points = tuple(
        TrajectoryPoint(
            s_m=index * step_m,
            x=index * step_m,
            y=0.0,
            curvature_per_m=curvature,
            target_speed_mps=speeds[index],
        )
        for index, curvature in enumerate(curvatures)
    )
    return Trajectory(
        frame_id="map",
        timestamp_s=3.0,
        points=points,
        valid=True,
        emergency_stop=False,
    )


def test_stage_b_preserves_path_and_builds_acceleration_limited_profile():
    source = _trajectory([0.0, 0.0, 0.0, 0.0], step_m=0.5)

    result = StageBPlanner(_config()).plan(source, initial_speed_mps=0.0)

    assert result.valid
    assert not result.emergency_stop
    assert [(point.x, point.y) for point in result.points] == [
        (point.x, point.y) for point in source.points
    ]
    assert result.points[0].target_speed_mps == 0.0
    assert all(point.target_speed_mps >= 0.0 for point in result.points)
    assert all(a.s_m < b.s_m for a, b in zip(result.points, result.points[1:]))
    assert result.points[-1].target_speed_mps < 6.0


def test_stage_b_caps_speed_from_curvature_and_combined_grip():
    source = _trajectory([0.5] * 6, step_m=1.0)

    result = StageBPlanner(_config()).plan(source, initial_speed_mps=1.0)

    assert result.valid, result.reason
    assert max(point.target_speed_mps for point in result.points) <= (4.0 / 0.5) ** 0.5 + 1e-6
    assert all(
        point.target_speed_mps**2 * abs(point.curvature_per_m) <= 4.0 + 1e-6
        for point in result.points
    )


def test_stage_b_brakes_before_a_curvature_limit():
    source = _trajectory([0.0, 0.0, 0.0, 0.5, 0.5, 0.5], step_m=1.0)

    result = StageBPlanner(_config()).plan(source, initial_speed_mps=4.0)

    assert result.valid, result.reason
    assert result.points[1].target_speed_mps < result.points[0].target_speed_mps
    assert max(point.target_speed_mps for point in result.points[3:]) <= (8.0**0.5) + 1e-6


def test_stage_b_propagates_stage_a_stop_unchanged():
    stop = Trajectory(
        frame_id="map",
        timestamp_s=4.0,
        points=(),
        valid=False,
        emergency_stop=True,
        reason="insufficient_cones",
    )

    result = StageBPlanner(_config()).plan(stop, initial_speed_mps=0.0)

    assert result is stop
    assert result.reason == "insufficient_cones"
    assert result.emergency_stop
    assert result.points == ()


def test_stage_b_stops_for_infeasible_initial_speed():
    source = _trajectory([0.5] * 5)

    result = StageBPlanner(_config()).plan(source, initial_speed_mps=3.0)

    assert result.emergency_stop
    assert not result.valid
    assert result.points == ()
    assert result.reason == "initial_speed_exceeds_curvature_limit"


def test_stage_b_stops_for_non_increasing_source_distance():
    source = _trajectory([0.0, 0.0, 0.0])
    malformed = Trajectory(
        frame_id=source.frame_id,
        timestamp_s=source.timestamp_s,
        points=(source.points[0], source.points[2], source.points[1]),
        valid=True,
        emergency_stop=False,
    )

    result = StageBPlanner(_config()).plan(malformed, initial_speed_mps=0.0)

    assert result.emergency_stop
    assert not result.valid
    assert result.points == ()
    assert result.reason == "non_increasing_trajectory_distance"
