"""ROS-facing glue for Stage C's global line and reactive MPPI path.

This module stays independent of ROS message types so the adapter can consume
the portable Stage C contracts directly from the EUFS node.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ..stage_b import GGEnvelope, StageBConfig, StageBPlanner
from ..types import Cone, Trajectory, VehicleState
from .config import StageCConfig
from .corridor import build_corridor, build_track_map
from .mppi import MPPIConfig, MPPIPlanner, ReferenceLine
from .pipeline import StageCPlanner


@dataclass(frozen=True)
class StageCAdapterResult:
    trajectory: Trajectory
    diagnostics: dict[str, object]


class StageCRosAdapter:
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
                maximum_cycle_time_ms=5000.0,
            )
        )
        steering_limit = float(maximum_steering_angle_rad)
        self.stage_c = StageCPlanner(
            StageCConfig(
                max_curvature_per_m=np.tan(steering_limit) / wheelbase_m,
                dense_spacing_m=dense_spacing_m,
                maximum_compute_time_ms=20000.0,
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

        # The reference speed profile is seeded from rest. The live MPPI and
        # local Stage B cycle use measured speed, so no startup speed is hidden.
        seed_from_rest = VehicleState(
            seed_state.x,
            seed_state.y,
            seed_state.yaw_rad,
            0.0,
            seed_state.timestamp_s,
            seed_state.frame_id,
        )
        global_result = self.stage_c.plan(seed_from_rest)
        if global_result.source != "racing_line":
            raise ValueError(
                f"stage_c_global_profile_failed:{global_result.reason}"
            )
        self.global_result = global_result
        self.reference = ReferenceLine.from_racing_line(
            line, self.corridor, global_result, spacing_m=0.5
        )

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
                clearance_margin_m=0.20,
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
        self.setup_diagnostics: dict[str, object] = {
            "map_blue_cones": len(self.track_map.left_xy),
            "map_yellow_cones": len(self.track_map.right_xy),
            "corridor_nodes": self.corridor.node_count,
            "track_length_m": round(self.corridor.length_m, 3),
            "global_line_compute_ms": line.diagnostics.get("compute_ms", "na"),
            "global_stage_b_compute_ms": global_stage_b.last_diagnostics.get(
                "compute_ms", "na"
            ),
            "setup_compute_ms": round((perf_counter() - started) * 1000.0, 3),
            "mppi_samples": mppi_samples,
            "mppi_horizon_s": mppi_horizon_s,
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
            return StageCAdapterResult(
                Trajectory(
                    state.frame_id,
                    state.timestamp_s,
                    (),
                    False,
                    True,
                    result.reason,
                ),
                diagnostics,
            )

        geometry = result.geometry_trajectory(spacing_m=0.25)
        if not geometry.valid and geometry.reason == "local_path_too_short":
            diagnostics["mode"] = "global_fallback"
            diagnostics["stage_b_result"] = "local_path_too_short"
            diagnostics["stage_b_compute_ms"] = "na"
            return StageCAdapterResult(self.global_result.trajectory, diagnostics)
        initial_speed_mps = state.speed_mps
        maximum_speed_mps = self.local_stage_b.config.maximum_speed_mps
        # Match the EUFS ground-truth odometry tolerance used by the Stage A
        # adapter: absorb only tiny measurement overshoot at the configured
        # cap and leave larger overspeed values for Stage B to reject.
        if maximum_speed_mps < initial_speed_mps <= maximum_speed_mps + 0.01:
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
            }
        )
        return StageCAdapterResult(profiled, diagnostics)
