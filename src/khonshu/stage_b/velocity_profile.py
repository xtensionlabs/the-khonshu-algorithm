"""Curvature and G-G constrained speed profiling for an open local path."""

from __future__ import annotations

from bisect import bisect_right
import math

import numpy as np

from .config import StageBConfig, GGEnvelope


class ProfileError(ValueError):
    """Raised when no physically feasible speed profile can be produced."""


def _interpolate(speed: float, grid: tuple[float, ...], values: tuple[float, ...]) -> float:
    if speed <= grid[0]:
        return values[0]
    if speed >= grid[-1]:
        return values[-1]
    upper = bisect_right(grid, speed)
    lower = upper - 1
    fraction = (speed - grid[lower]) / (grid[upper] - grid[lower])
    return values[lower] + fraction * (values[upper] - values[lower])


def _lateral_limit(speed: float, config: StageBConfig) -> float:
    envelope = config.envelope
    return (
        _interpolate(speed, envelope.speed_mps, envelope.max_lateral_accel_mps2)
        * config.safety_factor
    )


def _longitudinal_limit(
    speed: float,
    lateral_accel: float,
    config: StageBConfig,
    braking: bool,
) -> float:
    envelope: GGEnvelope = config.envelope
    lateral_limit = _lateral_limit(speed, config)
    utilization = abs(lateral_accel) / lateral_limit
    if utilization >= 1.0:
        return 0.0
    values = (
        envelope.max_braking_decel_mps2
        if braking
        else envelope.max_drive_accel_mps2
    )
    peak = _interpolate(speed, envelope.speed_mps, values) * config.safety_factor
    return peak * math.sqrt(max(0.0, 1.0 - utilization * utilization))


def _max_lateral_speed(curvature: float, config: StageBConfig) -> float:
    curvature = abs(float(curvature))
    if curvature <= 1e-12:
        return config.maximum_speed_mps

    def feasible(speed: float) -> bool:
        return speed * speed * curvature <= _lateral_limit(speed, config) + 1e-10

    samples = np.linspace(0.0, config.maximum_speed_mps, 65)
    feasible_indices = [index for index, speed in enumerate(samples) if feasible(float(speed))]
    if not feasible_indices:
        return 0.0
    index = feasible_indices[-1]
    if index == len(samples) - 1:
        return float(samples[index])

    low = float(samples[index])
    high = float(samples[index + 1])
    for _ in range(40):
        middle = 0.5 * (low + high)
        if feasible(middle):
            low = middle
        else:
            high = middle
    return low


def _segment_longitudinal_capacity(
    speed_start: float,
    speed_end: float,
    lateral_demand: float,
    config: StageBConfig,
    braking: bool,
) -> float:
    speeds = (
        speed_start,
        0.75 * speed_start + 0.25 * speed_end,
        0.5 * (speed_start + speed_end),
        0.25 * speed_start + 0.75 * speed_end,
        speed_end,
    )
    return min(
        _longitudinal_limit(speed, lateral_demand, config, braking)
        for speed in speeds
    )


def _braking_feasible(
    candidate_speed: float,
    next_speed: float,
    distance_m: float,
    curvature_start: float,
    curvature_end: float,
    config: StageBConfig,
) -> bool:
    required_decel = (candidate_speed**2 - next_speed**2) / (2.0 * distance_m)
    if required_decel <= 0.0:
        return True
    lateral_demand = max(
        candidate_speed**2 * abs(curvature_start),
        next_speed**2 * abs(curvature_end),
    )
    available = _segment_longitudinal_capacity(
        candidate_speed, next_speed, lateral_demand, config, braking=True
    )
    return required_decel <= available + 1e-8


def _drive_feasible(
    current_speed: float,
    candidate_speed: float,
    distance_m: float,
    curvature_start: float,
    curvature_end: float,
    config: StageBConfig,
) -> bool:
    required_accel = (candidate_speed**2 - current_speed**2) / (2.0 * distance_m)
    if required_accel <= 0.0:
        return True
    lateral_demand = max(
        current_speed**2 * abs(curvature_start),
        candidate_speed**2 * abs(curvature_end),
    )
    available = _segment_longitudinal_capacity(
        current_speed, candidate_speed, lateral_demand, config, braking=False
    )
    return required_accel <= available + 1e-8


def profile_speed(
    distance_m: np.ndarray,
    curvature_per_m: np.ndarray,
    initial_speed_mps: float,
    config: StageBConfig,
) -> np.ndarray:
    """Generate a curvature-limited profile with braking and drive passes."""

    if not math.isfinite(initial_speed_mps) or initial_speed_mps < 0.0:
        raise ProfileError("invalid_initial_speed")
    if initial_speed_mps > config.maximum_speed_mps + 1e-8:
        raise ProfileError("initial_speed_exceeds_vehicle_limit")
    if len(distance_m) != len(curvature_per_m) or len(distance_m) < 2:
        raise ProfileError("invalid_profile_geometry")

    speed_caps = np.asarray(
        [_max_lateral_speed(curvature, config) for curvature in curvature_per_m],
        dtype=float,
    )
    speeds = speed_caps.copy()

    # Brake back from each future curvature/speed limit.
    for index in range(len(speeds) - 2, -1, -1):
        upper = float(speeds[index])
        following = float(speeds[index + 1])
        if upper <= following or _braking_feasible(
            upper,
            following,
            float(distance_m[index + 1] - distance_m[index]),
            float(curvature_per_m[index]),
            float(curvature_per_m[index + 1]),
            config,
        ):
            continue
        low, high = min(upper, following), upper
        for _ in range(40):
            candidate = 0.5 * (low + high)
            if _braking_feasible(
                candidate,
                following,
                float(distance_m[index + 1] - distance_m[index]),
                float(curvature_per_m[index]),
                float(curvature_per_m[index + 1]),
                config,
            ):
                low = candidate
            else:
                high = candidate
        speeds[index] = low

    if initial_speed_mps > speed_caps[0] + 1e-7:
        raise ProfileError("initial_speed_exceeds_curvature_limit")
    if initial_speed_mps > speeds[0] + 1e-7:
        raise ProfileError("insufficient_braking_distance")

    speeds[0] = initial_speed_mps

    # Accelerate forward only where the G-G envelope permits it.
    for index in range(len(speeds) - 1):
        lower = float(speeds[index])
        upper = float(speeds[index + 1])
        if upper <= lower or _drive_feasible(
            lower,
            upper,
            float(distance_m[index + 1] - distance_m[index]),
            float(curvature_per_m[index]),
            float(curvature_per_m[index + 1]),
            config,
        ):
            continue
        low, high = lower, upper
        for _ in range(40):
            candidate = 0.5 * (low + high)
            if _drive_feasible(
                lower,
                candidate,
                float(distance_m[index + 1] - distance_m[index]),
                float(curvature_per_m[index]),
                float(curvature_per_m[index + 1]),
                config,
            ):
                low = candidate
            else:
                high = candidate
        speeds[index + 1] = low

    if not np.isfinite(speeds).all() or np.any(speeds < 0.0):
        raise ProfileError("non_finite_speed_profile")

    lateral_demand = speeds**2 * np.abs(curvature_per_m)
    for index, speed in enumerate(speeds):
        if lateral_demand[index] > _lateral_limit(float(speed), config) + 1e-6:
            raise ProfileError("lateral_gg_limit_violation")

    for index in range(len(speeds) - 1):
        segment_distance = float(distance_m[index + 1] - distance_m[index])
        required_ax = (speeds[index + 1] ** 2 - speeds[index] ** 2) / (
            2.0 * segment_distance
        )
        segment_ay = max(float(lateral_demand[index]), float(lateral_demand[index + 1]))
        braking = required_ax < 0.0
        available_ax = _segment_longitudinal_capacity(
            float(speeds[index]),
            float(speeds[index + 1]),
            segment_ay,
            config,
            braking=braking,
        )
        if abs(float(required_ax)) > available_ax + 1e-6:
            reason = "braking_gg_limit_violation" if braking else "drive_gg_limit_violation"
            raise ProfileError(reason)
    return speeds
