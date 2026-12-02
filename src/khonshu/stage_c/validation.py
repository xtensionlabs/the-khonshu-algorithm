"""Dense geometric verification of a closed path against its corridor.

The QP works on node offsets. Nothing it produces is trusted until the dense
reconstruction passes these checks: rectangular-footprint clearance to every
boundary cone, containment inside the track polygon, the curvature limit, and
C2 closure at the lap seam.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from .config import StageCConfig
from .corridor import TrackCorridor, signed_area


@dataclass(frozen=True)
class DensePath:
    """Dense samples of a closed spline (first sample not repeated)."""

    xy: np.ndarray
    heading_rad: np.ndarray
    curvature_per_m: np.ndarray
    s_m: np.ndarray
    t: np.ndarray
    length_m: float
    seam_position_gap_m: float
    seam_heading_gap_rad: float
    seam_curvature_gap_per_m: float


def sample_closed_spline(nodes: np.ndarray, spacing_m: float) -> DensePath:
    closed = np.vstack([nodes, nodes[:1]])
    chord = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    t_nodes = np.concatenate(([0.0], np.cumsum(chord)))
    spline = CubicSpline(t_nodes, closed, bc_type="periodic")
    total = float(t_nodes[-1])
    count = max(int(np.ceil(total / spacing_m)), 8)
    t = np.linspace(0.0, total, count, endpoint=False)

    def evaluate(tt: np.ndarray):
        p, d1, d2 = spline(tt), spline(tt, 1), spline(tt, 2)
        speed2 = d1[:, 0] ** 2 + d1[:, 1] ** 2
        kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / speed2**1.5
        return p, np.arctan2(d1[:, 1], d1[:, 0]), kappa

    xy, heading, kappa = evaluate(t)
    seam_p, seam_h, seam_k = evaluate(np.array([0.0, total]))
    heading_gap = abs(float(np.angle(np.exp(1j * (seam_h[1] - seam_h[0])))))
    seg = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    return DensePath(
        xy=xy,
        heading_rad=heading,
        curvature_per_m=kappa,
        s_m=s[:-1],
        t=t,
        length_m=float(s[-1]),
        seam_position_gap_m=float(np.linalg.norm(seam_p[1] - seam_p[0])),
        seam_heading_gap_rad=heading_gap,
        seam_curvature_gap_per_m=abs(float(seam_k[1] - seam_k[0])),
    )


def integrated_squared_curvature(path: DensePath) -> float:
    """Dense estimate of the integral of curvature squared over the lap."""

    ds = np.diff(np.concatenate((path.s_m, [path.length_m])))
    return float(np.sum(path.curvature_per_m**2 * ds))


def footprint_points(path: DensePath, config: StageCConfig) -> np.ndarray:
    """Corner and edge-midpoint samples of the rectangular footprint, (P, 8, 2)."""

    hl, hw = 0.5 * config.vehicle_length_m, 0.5 * config.vehicle_width_m
    local = np.array(
        [[hl, hw], [hl, -hw], [-hl, hw], [-hl, -hw],
         [hl, 0.0], [-hl, 0.0], [0.0, hw], [0.0, -hw]]
    )
    c, s = np.cos(path.heading_rad), np.sin(path.heading_rad)
    x = path.xy[:, 0, None] + c[:, None] * local[None, :, 0] - s[:, None] * local[None, :, 1]
    y = path.xy[:, 1, None] + s[:, None] * local[None, :, 0] + c[:, None] * local[None, :, 1]
    return np.stack([x, y], axis=2)


def rectangle_distance(path: DensePath, cones: np.ndarray, config: StageCConfig) -> np.ndarray:
    """Distance from each footprint rectangle to each cone center, (P, C)."""

    rel = cones[None, :, :] - path.xy[:, None, :]
    c, s = np.cos(path.heading_rad)[:, None], np.sin(path.heading_rad)[:, None]
    along = rel[..., 0] * c + rel[..., 1] * s
    lateral = -rel[..., 0] * s + rel[..., 1] * c
    outside_along = np.maximum(np.abs(along) - 0.5 * config.vehicle_length_m, 0.0)
    outside_lateral = np.maximum(np.abs(lateral) - 0.5 * config.vehicle_width_m, 0.0)
    return np.hypot(outside_along, outside_lateral)


def points_in_ring(points: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon test for ``points`` of shape (..., 2)."""

    flat = points.reshape(-1, 2)
    x, y = flat[:, 0:1], flat[:, 1:2]
    x1, y1 = ring[None, :, 0], ring[None, :, 1]
    x2, y2 = np.roll(ring[:, 0], -1)[None, :], np.roll(ring[:, 1], -1)[None, :]
    crosses = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_at = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    inside = np.sum(crosses & (x < x_at), axis=1) % 2 == 1
    return inside.reshape(points.shape[:-1])


@dataclass(frozen=True)
class DenseReport:
    ok: bool
    reasons: tuple[str, ...]
    min_clearance_m: float
    left_deficit_m: np.ndarray
    right_deficit_m: np.ndarray
    outside_left: np.ndarray
    outside_right: np.ndarray
    max_abs_curvature_per_m: float
    curvature_violation: bool


def validate_dense_path(
    path: DensePath, corridor: TrackCorridor, config: StageCConfig
) -> DenseReport:
    """Verify a dense closed path against the corridor and vehicle footprint.

    ``clearance = rectangle_distance - cone_radius - sampling_allowance`` is
    required to be at least ``clearance_margin_m`` for every boundary cone.
    """

    allowance = sampling_allowance_m(config)
    left_cones, right_cones = corridor.left_boundary_xy, corridor.right_boundary_xy
    left_clear = rectangle_distance(path, left_cones, config).min(axis=1) - config.cone_radius_m - allowance
    right_clear = rectangle_distance(path, right_cones, config).min(axis=1) - config.cone_radius_m - allowance
    left_deficit = np.maximum(config.clearance_margin_m - left_clear, 0.0)
    right_deficit = np.maximum(config.clearance_margin_m - right_clear, 0.0)

    left_inner = abs(signed_area(left_cones)) < abs(signed_area(right_cones))
    inner, outer = (left_cones, right_cones) if left_inner else (right_cones, left_cones)
    samples = footprint_points(path, config)
    outside_outer = ~points_in_ring(samples, outer).all(axis=1)
    inside_inner = points_in_ring(samples, inner).any(axis=1)
    outside_left = (outside_outer if not left_inner else inside_inner)
    outside_right = (outside_outer if left_inner else inside_inner)

    max_curv = float(np.max(np.abs(path.curvature_per_m)))
    curvature_violation = max_curv > config.max_curvature_per_m
    reasons = []
    if np.any(left_deficit > 0.0) or np.any(right_deficit > 0.0):
        reasons.append("footprint_clearance_below_margin")
    if outside_left.any() or outside_right.any():
        reasons.append("footprint_leaves_track_polygon")
    if curvature_violation:
        reasons.append("curvature_limit_exceeded")
    if path.seam_position_gap_m > config.closure_position_tol_m:
        reasons.append("closure_position_discontinuity")
    if path.seam_heading_gap_rad > config.closure_heading_tol_rad:
        reasons.append("closure_heading_discontinuity")
    if path.seam_curvature_gap_per_m > config.closure_curvature_tol_per_m:
        reasons.append("closure_curvature_discontinuity")
    return DenseReport(
        ok=not reasons,
        reasons=tuple(reasons),
        min_clearance_m=float(min(left_clear.min(), right_clear.min())),
        left_deficit_m=left_deficit,
        right_deficit_m=right_deficit,
        outside_left=outside_left,
        outside_right=outside_right,
        max_abs_curvature_per_m=max_curv,
        curvature_violation=curvature_violation,
    )


def sampling_allowance_m(config: StageCConfig) -> float:
    """Allowance for pose-sampling the swept footprint at ``dense_spacing_m``."""

    return 0.5 * config.dense_spacing_m
