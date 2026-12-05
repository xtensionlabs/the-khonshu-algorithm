"""Reactive local trajectory optimization: sampling-based MPPI around the line.

Model Predictive Path Integral control (Williams et al., ICRA 2016 / 2017 /
T-RO 2018) samples perturbed control sequences, rolls each through a vehicle
model, and updates the nominal sequence with the exponentiated-cost-weighted
average of the perturbations. It needs no gradients, so non-smooth costs such
as cone collisions and corridor walls are easy to express.

Scope and honesty notes
-----------------------
* Rollout model: kinematic bicycle with steering angle as a state and
  (acceleration, steering rate) as controls. It is appropriate below the
  tire-limit regime; a lateral-acceleration cost keeps rollouts inside the
  G-G lateral limit. It is *not* a dynamic tire model.
* Weighting is the plain ``exp(-(S - S_min) / lambda)`` update with the
  temperature normalized by the cost spread of the batch. The control-cost
  importance-sampling correction of the information-theoretic formulation is
  replaced by explicit effort/smoothness costs.
* The planner is independent of the global QP: it only needs a
  ``ReferenceLine`` (line, target speed, boundary distances) and cone points.
* Runtime is measured by ``examples/benchmark_stage_c.py``; no rate is
  claimed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from time import perf_counter
from typing import Optional

import numpy as np
from numba import njit, prange

from ..types import Trajectory, TrajectoryPoint, VehicleState
from .corridor import TrackCorridor, periodic_unit_normals, ray_distance
from .pipeline import StageCResult
from .racing_line import RacingLine


@njit(parallel=True, nogil=True)
def _rollout_costs_numba(
    controls_t: np.ndarray,
    table: np.ndarray,
    start: np.ndarray,
    cones_relative: np.ndarray,
    parameters: np.ndarray,
) -> np.ndarray:
    """Compute all sample costs without allocating per-horizon NumPy arrays."""

    steps, _, sample_count = controls_t.shape
    node_count = table.shape[1]
    dt = parameters[0]
    wheelbase = parameters[1]
    max_steer = parameters[2]
    max_speed = parameters[3]
    max_lateral_accel = parameters[4]
    half_length = parameters[5]
    half_width = parameters[6]
    cone_radius = parameters[7]
    clearance_margin = parameters[8]
    lateral_weight = parameters[9]
    heading_weight = parameters[10]
    speed_weight = parameters[11]
    boundary_weight = parameters[12]
    collision_penalty = parameters[13]
    accel_weight = parameters[14]
    steer_weight = parameters[15]
    steer_rate_weight = parameters[16]
    accel_smooth_weight = parameters[17]
    steer_smooth_weight = parameters[18]
    lateral_accel_weight = parameters[19]
    cone_weight = parameters[20]
    search_back = int(parameters[21])
    search_ahead = int(parameters[22])

    origin_x, origin_y = start[0], start[1]
    costs = np.zeros(sample_count)
    cone_count = cones_relative.shape[0]
    spread = 2.0 * half_length / 3.0
    soft_zone = 2.0 * clearance_margin
    wall = cone_radius + clearance_margin

    for sample in prange(sample_count):
        x, y, yaw, speed, steering = start[0], start[1], start[2], start[3], start[4]
        reference_index = int(start[5])
        previous_accel = 0.0
        previous_steer_rate = 0.0
        total = 0.0

        for step in range(steps):
            accel = controls_t[step, 0, sample]
            steer_rate = controls_t[step, 1, sample]
            steering = min(max(steering + steer_rate * dt, -max_steer), max_steer)
            speed = min(max(speed + accel * dt, 0.0), max_speed)

            old_cos_yaw, old_sin_yaw = math.cos(yaw), math.sin(yaw)
            x += speed * dt * old_cos_yaw
            y += speed * dt * old_sin_yaw
            tan_steering = math.tan(steering)
            yaw += (dt / wheelbase) * speed * tan_steering
            cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)

            closest_index = reference_index
            closest_distance2 = math.inf
            for offset in range(-search_back, search_ahead + 1):
                candidate = (reference_index + offset) % node_count
                dx_candidate = table[0, candidate] - x
                dy_candidate = table[1, candidate] - y
                distance2 = dx_candidate * dx_candidate + dy_candidate * dy_candidate
                if distance2 < closest_distance2:
                    closest_distance2 = distance2
                    closest_index = candidate
            reference_index = closest_index

            ref_cos = table[2, closest_index]
            ref_sin = table[3, closest_index]
            dx, dy = x - table[0, closest_index], y - table[1, closest_index]
            lateral_error = dy * ref_cos - dx * ref_sin
            cos_error = cos_yaw * ref_cos + sin_yaw * ref_sin
            sin_error = sin_yaw * ref_cos - cos_yaw * ref_sin
            heading_error = math.atan2(sin_error, cos_error)
            extent = half_width * abs(cos_error) + half_length * abs(sin_error)
            boundary_violation = max(
                lateral_error + extent - (table[5, closest_index] - wall), 0.0
            ) + max(
                extent - lateral_error - (table[6, closest_index] - wall), 0.0
            )
            lateral_accel_excess = max(
                abs(speed * speed * tan_steering) / wheelbase - max_lateral_accel,
                0.0,
            )
            total += (
                lateral_weight * lateral_error * lateral_error
                + heading_weight * heading_error * heading_error
                + speed_weight * (speed - table[4, closest_index]) ** 2
                + boundary_weight * boundary_violation * boundary_violation
                + lateral_accel_weight * lateral_accel_excess * lateral_accel_excess
                + accel_weight * accel * accel
                + steer_weight * steering * steering
                + steer_rate_weight * steer_rate * steer_rate
                + accel_smooth_weight * (accel - previous_accel) ** 2
                + steer_smooth_weight * (steer_rate - previous_steer_rate) ** 2
            )
            if boundary_violation > 0.0:
                total += collision_penalty

            if cone_count > 0:
                min_distance2 = math.inf
                x_relative, y_relative = x - origin_x, y - origin_y
                for cone_index in range(cone_count):
                    cone_x, cone_y = cones_relative[cone_index, 0], cones_relative[cone_index, 1]
                    for longitudinal_offset in (spread, 0.0, -spread):
                        px = x_relative + longitudinal_offset * cos_yaw
                        py = y_relative + longitudinal_offset * sin_yaw
                        dx_cone, dy_cone = cone_x - px, cone_y - py
                        distance2 = dx_cone * dx_cone + dy_cone * dy_cone
                        if distance2 < min_distance2:
                            min_distance2 = distance2
                clearance = math.sqrt(max(min_distance2, 0.0)) - half_width - cone_radius
                soft = max(soft_zone - clearance, 0.0)
                total += cone_weight * soft * soft
                if clearance < clearance_margin:
                    total += collision_penalty

            previous_accel = accel
            previous_steer_rate = steer_rate

        costs[sample] = total
    return costs


@dataclass(frozen=True)
class ReferenceLine:
    """Dense closed reference for MPPI: line, target speed, and boundary room."""

    xy: np.ndarray
    heading_rad: np.ndarray
    speed_mps: np.ndarray
    left_room_m: np.ndarray  # racing line -> left boundary cone line
    right_room_m: np.ndarray
    spacing_m: float

    def __post_init__(self) -> None:
        n = len(self.xy)
        if n < 8 or self.xy.shape != (n, 2):
            raise ValueError("reference needs >= 8 nodes of shape (N, 2)")
        for name in ("heading_rad", "speed_mps", "left_room_m", "right_room_m"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must have one entry per node")
        arrays = (self.xy, self.heading_rad, self.speed_mps, self.left_room_m, self.right_room_m)
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError("reference contains non-finite values")
        if np.any(self.speed_mps < 0.0) or np.any(self.left_room_m <= 0.0) or np.any(self.right_room_m <= 0.0):
            raise ValueError("reference speeds must be >= 0 and boundary room > 0")

    @classmethod
    def from_racing_line(
        cls,
        line: RacingLine,
        corridor: TrackCorridor,
        result: StageCResult,
        spacing_m: float = 0.5,
    ) -> "ReferenceLine":
        """Build a reference from a verified line and its Stage B profile."""

        if not line.valid or line.dense is None:
            raise ValueError("racing line is not valid")
        if result.source != "racing_line" or not result.trajectory.valid:
            raise ValueError("Stage B profile is not valid")
        dense = line.dense
        count = max(8, int(round(dense.length_m / spacing_m)))
        stations = np.linspace(0.0, dense.length_m, count, endpoint=False)
        ext_s = np.concatenate((dense.s_m, [dense.length_m]))

        def lap_interp(values: np.ndarray) -> np.ndarray:
            return np.interp(stations, ext_s, np.concatenate((values, values[:1])))

        xy = np.stack([lap_interp(dense.xy[:, 0]), lap_interp(dense.xy[:, 1])], axis=1)
        tangent = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
        heading = np.arctan2(tangent[:, 1], tangent[:, 0])
        normals = periodic_unit_normals(xy)
        left = ray_distance(xy, normals, corridor.left_boundary_xy)
        right = ray_distance(xy, -normals, corridor.right_boundary_xy)
        if not (np.isfinite(left).all() and np.isfinite(right).all()):
            raise ValueError("racing line normal misses a boundary")
        points = result.trajectory.points
        traj_s = np.asarray([p.s_m for p in points])
        traj_v = np.asarray([p.target_speed_mps for p in points])
        unrolled = result.start_s_m + np.mod(stations - result.start_s_m, dense.length_m)
        speeds = np.interp(unrolled - result.start_s_m, traj_s, traj_v)
        return cls(xy, heading, speeds, left, right, dense.length_m / count)


@dataclass(frozen=True)
class MPPIConfig:
    """MPPI settings. Vehicle limits are explicit (no guessed defaults)."""

    wheelbase_m: float
    max_steer_rad: float
    max_steer_rate_rad_s: float
    max_accel_mps2: float
    max_decel_mps2: float
    max_speed_mps: float
    max_lateral_accel_mps2: float
    vehicle_length_m: float = 2.4
    vehicle_width_m: float = 1.4
    cone_radius_m: float = 0.15
    clearance_margin_m: float = 0.20
    horizon_s: float = 2.0
    dt_s: float = 0.05
    samples: int = 1024
    target_ess_fraction: float = 0.03
    accel_noise_std: float = 1.5
    steer_rate_noise_std: float = 0.8
    obstacle_range_m: float = 25.0
    lateral_weight: float = 12.0
    heading_weight: float = 2.0
    speed_weight: float = 1.0
    boundary_weight: float = 400.0
    cone_weight: float = 200.0
    collision_penalty: float = 5000.0
    accel_weight: float = 0.02
    steer_weight: float = 0.2
    steer_rate_weight: float = 0.02
    accel_smooth_weight: float = 0.05
    steer_smooth_weight: float = 0.1
    lateral_accel_weight: float = 5.0
    maximum_cycle_time_ms: float = 50.0
    enforce_deadline: bool = True
    seed: int = 0
    search_back_nodes: int = 1
    search_ahead_nodes: int = 3

    def __post_init__(self) -> None:
        for name in (
            "wheelbase_m", "max_steer_rad", "max_steer_rate_rad_s", "max_accel_mps2",
            "max_decel_mps2", "max_speed_mps", "max_lateral_accel_mps2",
            "vehicle_length_m", "vehicle_width_m", "cone_radius_m", "horizon_s",
            "dt_s", "target_ess_fraction", "maximum_cycle_time_ms",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.samples < 8 or self.steps < 2:
            raise ValueError("need >= 8 samples and >= 2 horizon steps")

    @property
    def steps(self) -> int:
        return int(round(self.horizon_s / self.dt_s))


@dataclass(frozen=True)
class MPPIResult:
    valid: bool
    reason: str
    states: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))  # x, y, yaw, v, steer
    controls: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    frame_id: str = "map"
    timestamp_s: float = 0.0
    diagnostics: dict = field(default_factory=dict)

    def geometry_trajectory(self, spacing_m: float = 0.25) -> Trajectory:
        """Arc-length-resampled geometry with zero placeholder speeds.

        Hand this to Stage B (``StageBPlanner.plan``) to obtain G-G-feasible
        speeds for the local path; MPPI's rollout speeds are not reused.
        """

        stop = Trajectory(
            frame_id=self.frame_id, timestamp_s=self.timestamp_s, points=(),
            valid=False, emergency_stop=True,
            reason=self.reason or "local_path_too_short",
        )
        if not self.valid or len(self.states) < 2:
            return stop
        xy = self.states[:, :2]
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        arc = np.concatenate(([0.0], np.cumsum(seg)))
        keep = np.concatenate(([True], seg > 1e-6))
        arc_k, xy_k = arc[keep], xy[keep]
        if arc_k[-1] < 2.0 * spacing_m:
            return stop
        grid = np.arange(0.0, arc_k[-1], spacing_m)
        x, y = np.interp(grid, arc_k, xy_k[:, 0]), np.interp(grid, arc_k, xy_k[:, 1])
        # Use the kinematic rollout heading to estimate local curvature. A
        # second derivative of the short, resampled XY path amplifies tiny
        # position noise into extreme curvature and needlessly collapses the
        # Stage B speed profile.
        heading = np.unwrap(self.states[keep, 2])
        state_curvature = np.gradient(heading, arc_k)
        kappa = np.interp(grid, arc_k, state_curvature)
        points = tuple(
            TrajectoryPoint(float(grid[i]), float(x[i]), float(y[i]), float(kappa[i]), 0.0)
            for i in range(len(grid))
        )
        return Trajectory(self.frame_id, self.timestamp_s, points, True, False)


class MPPIPlanner:
    """Vectorized receding-horizon MPPI around a :class:`ReferenceLine`."""

    def __init__(self, config: MPPIConfig) -> None:
        self.config = config
        self._rng = np.random.default_rng(config.seed)
        self._nominal = np.zeros((config.steps, 2))
        self._index: Optional[int] = None
        self._table_cache: Optional[tuple[ReferenceLine, np.ndarray]] = None
        self.last_diagnostics: dict = {}
        self._warm_up_kernel()

    def _rollout_parameters(self) -> np.ndarray:
        cfg = self.config
        return np.asarray(
            [
                cfg.dt_s,
                cfg.wheelbase_m,
                cfg.max_steer_rad,
                cfg.max_speed_mps,
                cfg.max_lateral_accel_mps2,
                0.5 * cfg.vehicle_length_m,
                0.5 * cfg.vehicle_width_m,
                cfg.cone_radius_m,
                cfg.clearance_margin_m,
                cfg.lateral_weight,
                cfg.heading_weight,
                cfg.speed_weight,
                cfg.boundary_weight,
                cfg.collision_penalty,
                cfg.accel_weight,
                cfg.steer_weight,
                cfg.steer_rate_weight,
                cfg.accel_smooth_weight,
                cfg.steer_smooth_weight,
                cfg.lateral_accel_weight,
                cfg.cone_weight,
                cfg.search_back_nodes,
                cfg.search_ahead_nodes,
            ],
            dtype=np.float64,
        )

    def _warm_up_kernel(self) -> None:
        """Compile the rollout before the controller enters its live cycle."""

        table = np.zeros((7, 16), dtype=np.float64)
        table[0] = np.arange(16, dtype=np.float64) * 0.5
        table[2] = 1.0
        table[5] = table[6] = 10.0
        controls = np.zeros((self.config.steps, 2, 8), dtype=np.float64)
        start = np.zeros(6, dtype=np.float64)
        cones = np.zeros((0, 2), dtype=np.float64)
        _rollout_costs_numba(
            controls, table, start, cones, self._rollout_parameters()
        )

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.config.seed)
        self._nominal = np.zeros((self.config.steps, 2))
        self._index = None

    # ---------------------------------------------------------------- helpers
    def _table(self, ref: ReferenceLine) -> np.ndarray:
        """Reference lookup table, shape (7, M): x, y, cos, sin, v, left, right."""

        if self._table_cache is None or self._table_cache[0] is not ref:
            table = np.ascontiguousarray(
                np.stack(
                    [ref.xy[:, 0], ref.xy[:, 1], np.cos(ref.heading_rad),
                     np.sin(ref.heading_rad), ref.speed_mps, ref.left_room_m,
                     ref.right_room_m],
                    axis=0,
                )
            )
            self._table_cache = (ref, table)
        return self._table_cache[1]

    def _rollout(self, state0, controls_t, table, cones):
        """Run the batched kinematic rollout in the Numba-compiled kernel."""

        origin = np.asarray(state0[:2], dtype=np.float64)
        start = np.asarray(state0, dtype=np.float64)
        if len(cones):
            cones_relative = np.ascontiguousarray(
                np.asarray(cones, dtype=np.float64) - origin
            )
        else:
            cones_relative = np.zeros((0, 2), dtype=np.float64)
        return _rollout_costs_numba(
            np.ascontiguousarray(controls_t, dtype=np.float64),
            np.ascontiguousarray(table, dtype=np.float64),
            start,
            cones_relative,
            self._rollout_parameters(),
        )

    def _simulate(self, state0, controls) -> np.ndarray:
        """Kinematics-only rollout of one control sequence (scalar math)."""

        cfg = self.config
        x, y, psi, v, delta = state0[:5]
        states = np.zeros((len(controls) + 1, 5))
        states[0] = (x, y, psi, v, delta)
        for t, (a, omega) in enumerate(controls):
            delta = min(max(delta + omega * cfg.dt_s, -cfg.max_steer_rad), cfg.max_steer_rad)
            v = min(max(v + a * cfg.dt_s, 0.0), cfg.max_speed_mps)
            x += v * math.cos(psi) * cfg.dt_s
            y += v * math.sin(psi) * cfg.dt_s
            psi += v * math.tan(delta) / cfg.wheelbase_m * cfg.dt_s
            states[t + 1] = (x, y, psi, v, delta)
        return states

    def _weights(self, costs: np.ndarray) -> tuple[np.ndarray, float]:
        """Exponentiated-cost weights with the temperature set by bisection so
        the effective sample size hits ``target_ess_fraction * samples``.

        A fixed temperature is fragile here because hard-collision penalties
        make the cost distribution heavy-tailed; targeting the ESS is scale-free
        and deterministic.
        """

        delta = costs - np.min(costs)
        scale = max(float(np.mean(delta)), 1e-9)
        target = max(2.0, self.config.target_ess_fraction * len(costs))

        def ess_for(log_lambda: float) -> tuple[np.ndarray, float]:
            w = np.exp(-delta / (scale * 10.0**log_lambda))
            return w, float(np.sum(w) ** 2 / np.sum(w * w))

        low, high = -8.0, 2.0
        for _ in range(30):
            mid = 0.5 * (low + high)
            if ess_for(mid)[1] < target:
                low = mid
            else:
                high = mid
        return ess_for(high)

    # -------------------------------------------------------------------- API
    def plan(
        self,
        state: VehicleState,
        steering_angle_rad: float,
        reference: ReferenceLine,
        cones: Optional[np.ndarray] = None,
    ) -> MPPIResult:
        """Run one MPPI cycle. ``cones`` is an (C, 2) array of obstacle centers."""

        started = perf_counter()
        cfg = self.config
        table = self._table(reference)
        position = np.array([state.x, state.y])
        m = table.shape[1]
        if self._index is None:
            window = np.arange(m)
        else:
            window = (self._index + np.arange(-40, 41)) % m
        delta_xy = table[:2, window].T - position
        index0 = int(window[np.argmin(np.einsum("ij,ij->i", delta_xy, delta_xy))])
        self._index = index0

        obstacles = np.zeros((0, 2)) if cones is None else np.asarray(cones, float).reshape(-1, 2)
        if len(obstacles):
            rel = obstacles - position
            ahead = rel[:, 0] * math.cos(state.yaw_rad) + rel[:, 1] * math.sin(state.yaw_rad)
            near = (np.hypot(rel[:, 0], rel[:, 1]) <= cfg.obstacle_range_m) & (
                ahead > -(cfg.vehicle_length_m + 1.0)
            )
            obstacles = obstacles[near]

        steps = cfg.steps
        noise = self._rng.normal(size=(cfg.samples, steps, 2))
        noise[:, :, 0] *= cfg.accel_noise_std
        noise[:, :, 1] *= cfg.steer_rate_noise_std
        noise[0] = 0.0  # keep the previous nominal as a candidate
        limits_lo = np.array([-cfg.max_decel_mps2, -cfg.max_steer_rate_rad_s])
        limits_hi = np.array([cfg.max_accel_mps2, cfg.max_steer_rate_rad_s])
        controls = np.minimum(np.maximum(self._nominal[None] + noise, limits_lo), limits_hi)
        applied_noise = controls - self._nominal[None]
        controls_t = np.ascontiguousarray(controls.transpose(1, 2, 0))

        start = (state.x, state.y, state.yaw_rad, state.speed_mps, steering_angle_rad, index0)
        costs = self._rollout(start, controls_t, table, obstacles)
        weights, ess = self._weights(costs)
        total_weight = float(np.sum(weights))
        update = np.tensordot(weights / total_weight, applied_noise, axes=(0, 0))
        self._nominal = np.clip(self._nominal + update, limits_lo, limits_hi)

        trajectory_states = self._simulate(start, self._nominal)
        clearance, boundary = self._verify(trajectory_states, reference, table, obstacles)
        applied_controls = self._nominal.copy()
        # Warm start: shift the nominal sequence one step forward.
        self._nominal = np.vstack([self._nominal[1:], self._nominal[-1:]])

        elapsed_ms = (perf_counter() - started) * 1000.0
        diagnostics = {
            "samples": cfg.samples,
            "steps": steps,
            "best_sample_cost": float(np.min(costs)),
            "mean_sample_cost": float(np.mean(costs)),
            "effective_sample_size": ess,
            "min_footprint_clearance_m": clearance,
            "max_boundary_violation_m": boundary,
            "obstacles": int(len(obstacles)),
            "compute_ms": round(elapsed_ms, 3),
        }
        self.last_diagnostics = diagnostics
        reason = ""
        if clearance < cfg.clearance_margin_m:
            reason = "mppi_cone_clearance_below_margin"
        elif boundary > 1e-9:
            reason = "mppi_track_boundary_violation"
        elif cfg.enforce_deadline and elapsed_ms > cfg.maximum_cycle_time_ms:
            reason = "mppi_deadline_exceeded"
        return MPPIResult(
            valid=not reason,
            reason=reason,
            states=trajectory_states if not reason else np.zeros((0, 5)),
            controls=applied_controls if not reason else np.zeros((0, 2)),
            frame_id=state.frame_id,
            timestamp_s=state.timestamp_s,
            diagnostics=diagnostics,
        )

    def _verify(self, states, reference, table, cones) -> tuple[float, float]:
        """Exact-rectangle clearance and boundary violation of the nominal path."""

        cfg = self.config
        half_l, half_w = 0.5 * cfg.vehicle_length_m, 0.5 * cfg.vehicle_width_m
        x, y, psi = states[:, 0], states[:, 1], states[:, 2]
        clearance = math.inf
        if len(cones):
            rel = cones[None, :, :] - states[:, None, :2]
            c, s = np.cos(psi)[:, None], np.sin(psi)[:, None]
            along = rel[..., 0] * c + rel[..., 1] * s
            lateral = -rel[..., 0] * s + rel[..., 1] * c
            outside = np.hypot(
                np.maximum(np.abs(along) - half_l, 0.0), np.maximum(np.abs(lateral) - half_w, 0.0)
            )
            clearance = float(outside.min()) - cfg.cone_radius_m
        # boundary: nearest reference node per state (global but small K=T)
        d2 = (x[:, None] - table[0][None, :]) ** 2 + (y[:, None] - table[1][None, :]) ** 2
        row = table[:, np.argmin(d2, axis=1)].T
        dx, dy = x - row[:, 0], y - row[:, 1]
        e_lat = -dx * row[:, 3] + dy * row[:, 2]
        cos_e = np.cos(psi) * row[:, 2] + np.sin(psi) * row[:, 3]
        sin_e = np.sin(psi) * row[:, 2] - np.cos(psi) * row[:, 3]
        extent = half_w * np.abs(cos_e) + half_l * np.abs(sin_e)
        wall = cfg.cone_radius_m + cfg.clearance_margin_m
        violation = np.maximum(e_lat + extent - (row[:, 5] - wall), 0.0) + np.maximum(
            -e_lat + extent - (row[:, 6] - wall), 0.0
        )
        return clearance, float(violation.max())
