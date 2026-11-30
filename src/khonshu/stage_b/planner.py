"""Stage B trajectory generation and stop-safe orchestration."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from ..types import Trajectory, TrajectoryPoint
from .config import StageBConfig
from .geometry import GeometryError, prepare_geometry
from .velocity_profile import ProfileError, profile_speed


class StageBPlanner:
    """Apply a feasible speed profile to a validated Stage A trajectory."""

    def __init__(self, config: StageBConfig):
        self.config = config
        self.last_diagnostics: dict[str, object] = {}

    def plan(self, trajectory: Trajectory, initial_speed_mps: float) -> Trajectory:
        """Preserve Stage A geometry and assign curvature/G-G limited speeds."""

        started = perf_counter()
        if not trajectory.valid or trajectory.emergency_stop:
            self.last_diagnostics = {
                "result": "stage_a_stop",
                "reason": trajectory.reason,
            }
            return trajectory

        def stop(reason: str) -> Trajectory:
            elapsed_ms = (perf_counter() - started) * 1000.0
            self.last_diagnostics["result"] = reason
            self.last_diagnostics["compute_ms"] = round(elapsed_ms, 3)
            return Trajectory(
                frame_id=trajectory.frame_id,
                timestamp_s=trajectory.timestamp_s,
                points=(),
                valid=False,
                emergency_stop=True,
                reason=reason,
                compute_time_ms=trajectory.compute_time_ms + elapsed_ms,
            )

        self.last_diagnostics = {"algorithm": "curvature_gg_forward_backward"}
        try:
            distance, xy, curvature = prepare_geometry(
                trajectory, self.config.geometry_epsilon_m
            )
        except GeometryError as error:
            return stop(str(error))

        try:
            speeds = profile_speed(
                distance, curvature, initial_speed_mps, self.config
            )
        except ProfileError as error:
            return stop(str(error))

        points = tuple(
            TrajectoryPoint(
                s_m=float(distance[index]),
                x=float(xy[index, 0]),
                y=float(xy[index, 1]),
                curvature_per_m=float(curvature[index]),
                target_speed_mps=float(speeds[index]),
            )
            for index in range(len(speeds))
        )
        segment_accel = np.diff(speeds**2) / (2.0 * np.diff(distance))
        elapsed_ms = (perf_counter() - started) * 1000.0
        self.last_diagnostics.update(
            {
                "result": "ok",
                "points": len(points),
                "distance_m": round(float(distance[-1]), 3),
                "minimum_speed_mps": round(float(np.min(speeds)), 3),
                "maximum_speed_mps": round(float(np.max(speeds)), 3),
                "maximum_lateral_accel_mps2": round(
                    float(np.max(speeds**2 * np.abs(curvature))), 3
                ),
                "maximum_longitudinal_accel_mps2": round(
                    float(np.max(segment_accel)), 3
                ),
                "maximum_braking_decel_mps2": round(
                    float(max(0.0, -float(np.min(segment_accel)))), 3
                ),
                "compute_ms": round(elapsed_ms, 3),
            }
        )
        if elapsed_ms > self.config.maximum_cycle_time_ms:
            return stop("stage_b_deadline_exceeded")

        return Trajectory(
            frame_id=trajectory.frame_id,
            timestamp_s=trajectory.timestamp_s,
            points=points,
            valid=True,
            emergency_stop=False,
            compute_time_ms=trajectory.compute_time_ms + elapsed_ms,
        )
