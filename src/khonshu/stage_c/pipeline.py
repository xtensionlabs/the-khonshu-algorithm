"""Stage C orchestration: racing line -> Stage B speed profile.

Stage C never publishes speeds of its own for the global line. The lap geometry
is handed to Stage B with zero placeholder speeds, so every speed in the
returned trajectory was computed by Stage B for *this* geometry.

There is no silent fallback. If the racing line or Stage B rejects the plan,
the result is an explicit stop with the reason; the caller (an adapter) decides
whether to keep following Stage A's validated centerline, and must record that
choice. Stage A's own stop behavior is untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

import numpy as np

from ..stage_b import StageBPlanner
from ..types import Trajectory, VehicleState
from .config import StageCConfig
from .corridor import TrackCorridor
from .qp import QPSolver
from .racing_line import GlobalRacingLinePlanner, RacingLine


@dataclass(frozen=True)
class StageCResult:
    """Outcome of chaining the racing line into Stage B."""

    trajectory: Trajectory
    source: str  # "racing_line" or "stop"
    reason: str = ""
    start_s_m: float = 0.0
    start_offset_m: float = 0.0
    diagnostics: dict = field(default_factory=dict)


class StageCPlanner:
    """Global racing line (C1) feeding Stage B. See ``MPPIPlanner`` for C2."""

    def __init__(
        self,
        config: StageCConfig,
        stage_b: StageBPlanner,
        solver: Optional[QPSolver] = None,
        max_start_offset_m: float = 2.0,
    ) -> None:
        self.config = config
        self.stage_b = stage_b
        self.global_planner = GlobalRacingLinePlanner(config, solver)
        self.max_start_offset_m = max_start_offset_m
        self.racing_line: Optional[RacingLine] = None

    def update_map(self, corridor: TrackCorridor) -> RacingLine:
        """Solve and verify a new global line (lap-boundary, not per-cycle)."""

        self.racing_line = self.global_planner.plan(corridor)
        return self.racing_line

    def locate(self, state: VehicleState) -> tuple[float, float, float]:
        """Return (station_m, signed_lateral_offset_m, heading_error_rad)."""

        line = self.racing_line
        if line is None or not line.valid or line.dense is None:
            raise RuntimeError("no valid racing line")
        dense = line.dense
        delta = dense.xy - np.array([state.x, state.y])
        index = int(np.argmin(np.einsum("ij,ij->i", delta, delta)))
        heading = float(dense.heading_rad[index])
        lateral = float(
            -delta[index, 0] * -math.sin(heading) + -delta[index, 1] * math.cos(heading)
        )
        error = math.atan2(
            math.sin(state.yaw_rad - heading), math.cos(state.yaw_rad - heading)
        )
        return float(dense.s_m[index]), lateral, error

    def plan(
        self,
        state: VehicleState,
        horizon_m: Optional[float] = None,
        spacing_m: float = 0.5,
    ) -> StageCResult:
        """Unroll the racing line ahead of the vehicle and profile it with Stage B."""

        line = self.racing_line
        if line is None or not line.valid:
            reason = "no_valid_racing_line" if line is None else line.reason
            return self._stop(state, reason or "racing_line_invalid")
        station, offset, heading_error = self.locate(state)
        if abs(offset) > self.max_start_offset_m:
            return self._stop(state, "vehicle_far_from_racing_line", station, offset)
        if abs(heading_error) > 0.5 * math.pi:
            return self._stop(state, "vehicle_heading_opposes_racing_line", station, offset)
        assert line.dense is not None
        window = (
            line.dense.length_m + 20.0 if horizon_m is None else float(horizon_m)
        )
        geometry = line.lap_trajectory(
            start_s_m=station,
            length_m=window,
            spacing_m=spacing_m,
            timestamp_s=state.timestamp_s,
        )
        profiled = self.stage_b.plan(geometry, state.speed_mps)
        if not profiled.valid:
            return StageCResult(
                trajectory=profiled,
                source="stop",
                reason=profiled.reason,
                start_s_m=station,
                start_offset_m=offset,
                diagnostics=dict(self.stage_b.last_diagnostics),
            )
        return StageCResult(
            trajectory=profiled,
            source="racing_line",
            start_s_m=station,
            start_offset_m=offset,
            diagnostics=dict(self.stage_b.last_diagnostics),
        )

    def _stop(
        self,
        state: VehicleState,
        reason: str,
        station: float = 0.0,
        offset: float = 0.0,
    ) -> StageCResult:
        stop = Trajectory(
            frame_id=state.frame_id,
            timestamp_s=state.timestamp_s,
            points=(),
            valid=False,
            emergency_stop=True,
            reason=reason,
        )
        return StageCResult(stop, "stop", reason, station, offset)
