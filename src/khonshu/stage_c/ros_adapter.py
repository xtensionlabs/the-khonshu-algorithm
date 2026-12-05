"""Simulator-neutral adapter for Stage C's global line and reactive MPPI path.

Simulator-specific nodes convert their track and state messages into the
portable Khonshu contracts, then use this adapter for the same C1, C2, and
Stage B planning chain. No ROS message types enter this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ..stage_b import GGEnvelope, StageBConfig, StageBPlanner
from ..types import Cone, Trajectory, TrajectoryPoint, VehicleState
from .config import StageCConfig
from .corridor import build_corridor, build_track_map
from .mppi import MPPIConfig, MPPIPlanner, ReferenceLine
from .pipeline import StageCPlanner


@dataclass(frozen=True)
class StageCAdapterResult:
    trajectory: Trajectory
    diagnostics: dict[str, object]


class StageCAdapter:
    """Build C1 once from a closed map, then run C2 and Stage B per cycle."""

    def __init__(
        self,
        cones: list[Cone],
        seed_state: VehicleState,
        *,
        envelope: GGEnvelope,
        maximum_speed_mps: float,
        stage_b_safety_factor: float,
        wheelbase_m: float = 1.55,
        maximum_steering_angle_rad: float = 0.45,
        maximum_steering_rate_rad_s: float = 0.8,
        maximum_cone_gap_m: float = 6.0,
        max_tightening_rounds: int = 8,
        dense_spacing_m: float = 0.02,
        mppi_samples: int = 256,
        mppi_horizon_s: float = 1.5,
        mppi_deadline_ms: float = 50.0,
        local_stage_b_maximum_cycle_time_ms: float = 100.0,
        reference_start_speed_mps: float = 0.0,
        global_line_deadline_ms: float = 60000.0,
        clearance_margin_m: float = 0.20,
        fallback_preview_length_m: float = 12.0,
        minimum_local_preview_m: float = 3.0,
    ) -> None:
        started = perf_counter()
        self.track_map = build_track_map(
            cones,
            maximum_cone_gap_m=maximum_cone_gap_m,
            frame_id=seed_state.frame_id,
        )
        self.corridor = build_corridor(self.track_map, node_spacing_m=1.0)

        global_stage_b = StageBPlanner(
            StageBConfig(
                envelope=envelope,
                maximum_speed_mps=maximum_speed_mps,
                safety_factor=stage_b_safety_factor,
                maximum_cycle_time_ms=20000.0,
            )
        )
        steering_limit = float(maximum_steering_angle_rad)
        self.stage_c = StageCPlanner(
            StageCConfig(
                max_curvature_per_m=np.tan(steering_limit) / wheelbase_m,
                clearance_margin_m=clearance_margin_m,
                dense_spacing_m=dense_spacing_m,
                maximum_compute_time_ms=global_line_deadline_ms,
                max_tightening_rounds=max_tightening_rounds,
            ),
            global_stage_b,
        )
        line = self.stage_c.update_map(self.corridor)
        if not line.valid:
            failure_keys = (
                "compute_ms",
                "qp_status",
                "qp_solve_ms",
                "tightening_rounds",
                "min_clearance_m",
                "max_abs_curvature_per_m",
                "dense_failure_reasons",
            )
            failure_summary = {
                key: line.diagnostics[key]
                for key in failure_keys
                if key in line.diagnostics
            }
            raise ValueError(
                "stage_c_global_line_failed:"
                f"{line.reason}:{failure_summary}"
            )

        if not np.isfinite(reference_start_speed_mps) or reference_start_speed_mps < 0.0:
            raise ValueError("reference_start_speed_mps must be finite and non-negative")
        dense_line = self.stage_c.racing_line.dense
        assert dense_line is not None
        seed_delta = dense_line.xy - np.array([seed_state.x, seed_state.y])
        anchor_index = int(np.argmin(np.einsum("ij,ij->i", seed_delta, seed_delta)))
        anchor_x, anchor_y = map(float, dense_line.xy[anchor_index])
        anchor_yaw = float(dense_line.heading_rad[anchor_index])
        # Seed the closed reference at a caller-selected speed. A simulator
        # adapter can choose a rolling lap-seam speed. Snap the speed-profile
        # anchor onto the verified line so a simulator spawn offset does not
        # make global profile construction fail the line-tracking gate.
        seed_candidates = [float(reference_start_speed_mps)]
        seed_candidates.extend(
            float(speed)
            for speed in np.linspace(reference_start_speed_mps, 0.0, 9)[1:]
        )
        global_result = None
        selected_seed_speed = float(reference_start_speed_mps)
        for selected_seed_speed in dict.fromkeys(seed_candidates):
            profile_seed = VehicleState(
                anchor_x,
                anchor_y,
                anchor_yaw,
                selected_seed_speed,
                seed_state.timestamp_s,
                seed_state.frame_id,
            )
            candidate = self.stage_c.plan(profile_seed)
            if candidate.source == "racing_line":
                global_result = candidate
                break
        if global_result is None:
            candidate = self.stage_c.plan(
                VehicleState(
                    anchor_x,
                    anchor_y,
                    anchor_yaw,
                    0.0,
                    seed_state.timestamp_s,
                    seed_state.frame_id,
                )
            )
            raise ValueError(
                f"stage_c_global_profile_failed:{candidate.reason}"
            )
        self.reference_start_speed_mps = selected_seed_speed
        self.global_result = global_result
        self.reference = ReferenceLine.from_racing_line(
            line, self.corridor, global_result, spacing_m=0.5
        )
        if not np.isfinite(fallback_preview_length_m) or fallback_preview_length_m <= 0.0:
            raise ValueError("fallback_preview_length_m must be finite and positive")
        self.fallback_preview_length_m = float(fallback_preview_length_m)
        if not np.isfinite(minimum_local_preview_m) or minimum_local_preview_m <= 0.0:
            raise ValueError("minimum_local_preview_m must be finite and positive")
        self.minimum_local_preview_m = float(minimum_local_preview_m)

        maximum_lateral = min(envelope.max_lateral_accel_mps2) * stage_b_safety_factor
        maximum_drive = min(envelope.max_drive_accel_mps2) * stage_b_safety_factor
        maximum_braking = min(envelope.max_braking_decel_mps2) * stage_b_safety_factor
        self.mppi = MPPIPlanner(
            MPPIConfig(
                wheelbase_m=wheelbase_m,
                max_steer_rad=steering_limit,
                max_steer_rate_rad_s=maximum_steering_rate_rad_s,
                max_accel_mps2=maximum_drive,
                max_decel_mps2=maximum_braking,
                max_speed_mps=maximum_speed_mps,
                max_lateral_accel_mps2=maximum_lateral,
                vehicle_length_m=2.4,
                vehicle_width_m=1.4,
                cone_radius_m=0.15,
                clearance_margin_m=clearance_margin_m,
                horizon_s=mppi_horizon_s,
                dt_s=0.05,
                samples=mppi_samples,
                maximum_cycle_time_ms=mppi_deadline_ms,
                enforce_deadline=True,
            )
        )
        self.local_stage_b = StageBPlanner(
            StageBConfig(
                envelope=envelope,
                maximum_speed_mps=maximum_speed_mps,
                safety_factor=stage_b_safety_factor,
                maximum_cycle_time_ms=local_stage_b_maximum_cycle_time_ms,
            )
        )
        global_profile_speeds = np.asarray(
            [point.target_speed_mps for point in global_result.trajectory.points],
            dtype=float,
        )
        global_profile_curvature = np.asarray(
            [point.curvature_per_m for point in global_result.trajectory.points],
            dtype=float,
        )
        self.setup_diagnostics: dict[str, object] = {
            "map_blue_cones": len(self.track_map.left_xy),
            "map_yellow_cones": len(self.track_map.right_xy),
            "corridor_nodes": self.corridor.node_count,
            "track_length_m": round(self.corridor.length_m, 3),
            "global_line_compute_ms": line.diagnostics.get("compute_ms", "na"),
            "global_stage_b_compute_ms": global_stage_b.last_diagnostics.get(
                "compute_ms", "na"
            ),
            "global_profile_min_speed_mps": round(
                float(np.min(global_profile_speeds)), 3
            ),
            "global_profile_mean_speed_mps": round(
                float(np.mean(global_profile_speeds)), 3
            ),
            "global_profile_p90_speed_mps": round(
                float(np.percentile(global_profile_speeds, 90)), 3
            ),
            "global_profile_max_speed_mps": round(
                float(np.max(global_profile_speeds)), 3
            ),
            "global_profile_max_curvature_per_m": round(
                float(np.max(np.abs(global_profile_curvature))), 3
            ),
            "setup_compute_ms": round((perf_counter() - started) * 1000.0, 3),
            "mppi_samples": mppi_samples,
            "mppi_horizon_s": mppi_horizon_s,
            "minimum_local_preview_m": self.minimum_local_preview_m,
            "reference_start_speed_mps": selected_seed_speed,
        }

    def plan(
        self,
        state: VehicleState,
        steering_angle_rad: float,
        cones: list[Cone],
    ) -> StageCAdapterResult:
        """Run one MPPI cycle and profile its verified local geometry with B."""

        obstacles = np.asarray([(cone.x, cone.y) for cone in cones], dtype=float)
        if obstacles.size == 0:
            obstacles = np.zeros((0, 2), dtype=float)
        result = self.mppi.plan(
            state,
            steering_angle_rad,
            self.reference,
            obstacles,
        )
        diagnostics = dict(result.diagnostics)
        diagnostics["mppi_reason"] = result.reason
        if not result.valid:
            return self._global_fallback(diagnostics, result.reason, state)

        geometry = result.geometry_trajectory(spacing_m=0.25)
        if not geometry.valid:
            return self._global_fallback(diagnostics, geometry.reason, state)
        geometry_length_m = float(geometry.points[-1].s_m) if geometry.points else 0.0
        diagnostics["local_geometry_length_m"] = round(geometry_length_m, 3)
        if geometry_length_m < self.minimum_local_preview_m:
            return self._global_fallback(
                diagnostics,
                f"local_preview_too_short:{geometry_length_m:.3f}m",
                state,
            )
        initial_speed_mps = state.speed_mps
        maximum_speed_mps = self.local_stage_b.config.maximum_speed_mps
        # Profile from the configured cap when the simulator state is already
        # overspeed. The follower still sees the measured speed and brakes
        # against the resulting capped profile; rejecting the local plan here
        # would unnecessarily discard a valid C2 path.
        if initial_speed_mps > maximum_speed_mps:
            diagnostics["initial_speed_overspeed_mps"] = round(
                initial_speed_mps - maximum_speed_mps, 3
            )
            initial_speed_mps = maximum_speed_mps
        profiled = self.local_stage_b.plan(geometry, initial_speed_mps)
        diagnostics.update(
            {
                "stage_b_result": self.local_stage_b.last_diagnostics.get(
                    "result", "not_run"
                ),
                "stage_b_compute_ms": self.local_stage_b.last_diagnostics.get(
                    "compute_ms", "na"
                ),
                "stage_b_minimum_speed_mps": self.local_stage_b.last_diagnostics.get(
                    "minimum_speed_mps", "na"
                ),
                "stage_b_maximum_speed_mps": self.local_stage_b.last_diagnostics.get(
                    "maximum_speed_mps", "na"
                ),
                "stage_b_maximum_lateral_accel_mps2": (
                    self.local_stage_b.last_diagnostics.get(
                        "maximum_lateral_accel_mps2", "na"
                    )
                ),
                "local_geometry_max_abs_curvature_per_m": round(
                    max(
                        (abs(point.curvature_per_m) for point in geometry.points),
                        default=0.0,
                    ),
                    3,
                ),
            }
        )
        reference_delta = self.reference.xy - np.asarray([state.x, state.y])
        reference_index = int(
            np.argmin(np.einsum("ij,ij->i", reference_delta, reference_delta))
        )
        diagnostics["global_reference_speed_mps"] = round(
            float(self.reference.speed_mps[reference_index]), 3
        )
        if not profiled.valid:
            return self._global_fallback(
                diagnostics,
                str(self.local_stage_b.last_diagnostics.get("result", profiled.reason)),
                state,
            )
        return StageCAdapterResult(profiled, diagnostics)

    def _global_fallback(
        self,
        diagnostics: dict[str, object],
        reason: str,
        state: VehicleState,
        speed_limit_mps: float | None = None,
    ) -> StageCAdapterResult:
        """Publish only the forward C1 segment when a local C2 cycle fails.

        The complete closed trajectory is ambiguous to nearest-point followers:
        at the lap seam or a nearby crossing they can select a point from a
        different part of the circuit. The MPPI cursor identifies the current
        branch, so keep this fallback local and roll it forward from that node.
        """

        ref = self.reference
        node_count = len(ref.xy)
        cursor = getattr(self.mppi, "_index", None)
        if cursor is None or not 0 <= int(cursor) < node_count:
            delta = ref.xy - np.asarray([state.x, state.y])
            distance = np.linalg.norm(delta, axis=1)
            heading_error = np.abs(
                (ref.heading_rad - state.yaw_rad + np.pi) % (2.0 * np.pi) - np.pi
            )
            cursor = int(np.argmin(distance + 1.5 * heading_error))
        else:
            cursor = int(cursor)

        interval_count = min(
            node_count - 1,
            max(1, int(np.ceil(self.fallback_preview_length_m / ref.spacing_m))),
        )
        indices = (cursor + np.arange(interval_count + 1)) % node_count
        xy = ref.xy[indices]
        headings = np.unwrap(ref.heading_rad[indices])
        distances = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        stations = np.concatenate(([0.0], np.cumsum(distances)))
        if len(stations) > 2 and np.all(np.diff(stations) > 1e-9):
            curvature = np.gradient(headings, stations, edge_order=2)
        else:
            curvature = np.zeros(len(indices), dtype=float)
        if speed_limit_mps is not None and (
            not np.isfinite(speed_limit_mps) or speed_limit_mps <= 0.0
        ):
            raise ValueError("speed_limit_mps must be finite and positive")
        trajectory = Trajectory(
            frame_id=state.frame_id,
            timestamp_s=state.timestamp_s,
            points=tuple(
                TrajectoryPoint(
                    float(stations[i]),
                    float(xy[i, 0]),
                    float(xy[i, 1]),
                    float(curvature[i]),
                    min(float(ref.speed_mps[indices[i]]), speed_limit_mps)
                    if speed_limit_mps is not None
                    else float(ref.speed_mps[indices[i]]),
                )
                for i in range(len(indices))
            ),
            valid=True,
            emergency_stop=False,
        )

        diagnostics.update(
            {
                "mode": "global_fallback",
                "fallback_reason": reason,
                "stage_b_result": "global_profile_verified",
                "stage_b_compute_ms": "na",
                "fallback_start_index": cursor,
                "fallback_preview_length_m": round(float(stations[-1]), 3),
            }
        )
        return StageCAdapterResult(trajectory, diagnostics)

    def verified_global_fallback(
        self,
        state: VehicleState,
        reason: str,
        maximum_speed_mps: float | None = None,
    ) -> StageCAdapterResult:
        """Return the forward C1 segment for a simulator's recovery path."""

        return self._global_fallback(
            {"mode": "global_fallback"},
            reason,
            state,
            speed_limit_mps=maximum_speed_mps,
        )


# Keep the former name for existing simulator integrations.
StageCRosAdapter = StageCAdapter
