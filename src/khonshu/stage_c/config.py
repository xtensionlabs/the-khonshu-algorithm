"""Configuration for Stage C global racing-line optimization."""

from __future__ import annotations

from dataclasses import dataclass
import math


def _positive(obj: object, *names: str) -> None:
    for name in names:
        value = getattr(obj, name)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class StageCConfig:
    """Vehicle footprint, clearance policy, and QP settings.

    ``max_curvature_per_m`` has no default: it must come from the measured
    steering/wheelbase limit (``tan(delta_max) / wheelbase``).

    Lateral room for the line is
    ``boundary_distance - cone_radius - vehicle_width / 2 - clearance_margin``.
    The rectangular footprint (length x width) is then verified densely;
    stations that fail are tightened and re-solved.
    """

    max_curvature_per_m: float
    vehicle_length_m: float = 2.4
    vehicle_width_m: float = 1.4
    cone_radius_m: float = 0.15
    clearance_margin_m: float = 0.20
    node_spacing_m: float = 1.0
    dense_spacing_m: float = 0.1
    curvature_weight: float = 1.0
    offset_weight: float = 1e-6
    smoothness_weight: float = 5e-2
    slack_weight: float = 1e3
    max_offset_slope: float = 0.6
    curvature_utilization: float = 0.95
    trust_radius_m: float = 1.5
    damping_floor: float = 1e-5
    damping_ceiling: float = 1e3
    relative_gain_tolerance: float = 1e-4
    max_sqp_iterations: int = 12
    convergence_tolerance_m: float = 5e-3
    max_tightening_rounds: int = 4
    maximum_compute_time_ms: float = 20000.0
    closure_position_tol_m: float = 1e-6
    closure_heading_tol_rad: float = 1e-6
    closure_curvature_tol_per_m: float = 1e-3

    def __post_init__(self) -> None:
        _positive(
            self,
            "max_curvature_per_m",
            "vehicle_length_m",
            "vehicle_width_m",
            "cone_radius_m",
            "node_spacing_m",
            "dense_spacing_m",
            "curvature_weight",
            "slack_weight",
            "max_offset_slope",
            "trust_radius_m",
            "damping_floor",
            "damping_ceiling",
            "relative_gain_tolerance",
            "convergence_tolerance_m",
            "maximum_compute_time_ms",
        )
        for name in ("clearance_margin_m", "offset_weight", "smoothness_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not 0.0 < self.curvature_utilization <= 1.0:
            raise ValueError("curvature_utilization must be in (0, 1]")
        if self.dense_spacing_m > self.node_spacing_m:
            raise ValueError("dense_spacing_m must not exceed node_spacing_m")
        if self.max_sqp_iterations < 1 or self.max_tightening_rounds < 0:
            raise ValueError("iteration limits must be positive")

    @property
    def half_width_m(self) -> float:
        return 0.5 * self.vehicle_width_m

    @property
    def lateral_clearance_m(self) -> float:
        """Distance the line must keep from a boundary cone center.

        Includes half the dense pose spacing as an allowance for sampling the
        swept footprint, matching the dense validator.
        """

        return (
            self.cone_radius_m
            + self.half_width_m
            + self.clearance_margin_m
            + 0.5 * self.dense_spacing_m
        )
