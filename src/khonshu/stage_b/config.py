"""Vehicle and runtime configuration for Stage B trajectory generation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple


def _finite_tuple(name: str, values: Tuple[float, ...]) -> Tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result or not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain finite values")
    return result


@dataclass(frozen=True)
class GGEnvelope:
    """Speed-indexed peak acceleration limits for a symmetric G-G ellipse.

    The longitudinal limits are positive magnitudes. Combined lateral and
    longitudinal demand is evaluated with an ellipse at each speed. Callers
    should populate this from a simulator model or measured vehicle data.
    """

    speed_mps: Tuple[float, ...]
    max_lateral_accel_mps2: Tuple[float, ...]
    max_drive_accel_mps2: Tuple[float, ...]
    max_braking_decel_mps2: Tuple[float, ...]

    def __post_init__(self) -> None:
        speed = _finite_tuple("speed_mps", self.speed_mps)
        lateral = _finite_tuple(
            "max_lateral_accel_mps2", self.max_lateral_accel_mps2
        )
        drive = _finite_tuple("max_drive_accel_mps2", self.max_drive_accel_mps2)
        braking = _finite_tuple(
            "max_braking_decel_mps2", self.max_braking_decel_mps2
        )
        if len(speed) < 2 or not math.isclose(speed[0], 0.0, abs_tol=1e-12):
            raise ValueError("G-G speed grid must have at least two entries and start at 0")
        if any(second <= first for first, second in zip(speed, speed[1:])):
            raise ValueError("G-G speed grid must be strictly increasing")
        if any(len(values) != len(speed) for values in (lateral, drive, braking)):
            raise ValueError("all G-G limit arrays must match the speed grid")
        if any(value <= 0.0 for values in (lateral, drive, braking) for value in values):
            raise ValueError("G-G acceleration limits must be positive")
        object.__setattr__(self, "speed_mps", speed)
        object.__setattr__(self, "max_lateral_accel_mps2", lateral)
        object.__setattr__(self, "max_drive_accel_mps2", drive)
        object.__setattr__(self, "max_braking_decel_mps2", braking)


@dataclass(frozen=True)
class StageBConfig:
    """Explicit vehicle limits and runtime budget for Stage B."""

    envelope: GGEnvelope
    maximum_speed_mps: float
    safety_factor: float
    maximum_cycle_time_ms: float = 30.0
    geometry_epsilon_m: float = 1e-6

    def __post_init__(self) -> None:
        for name in (
            "maximum_speed_mps",
            "maximum_cycle_time_ms",
            "geometry_epsilon_m",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            not math.isfinite(self.safety_factor)
            or self.safety_factor <= 0.0
            or self.safety_factor > 1.0
        ):
            raise ValueError("safety_factor must be in (0, 1]")
        if self.maximum_speed_mps > self.envelope.speed_mps[-1]:
            raise ValueError("maximum speed exceeds the configured G-G envelope")
