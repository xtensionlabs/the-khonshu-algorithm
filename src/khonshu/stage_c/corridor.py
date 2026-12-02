"""Portable closed-track map and corridor contracts for Stage C.

``TrackMap`` is what a mapping/loop-closure back end (e.g. GraphSLAM) supplies:
the left and right boundary cones of a *closed* track, each as an ordered ring
in the direction of travel. ``TrackCorridor`` is the derived, validated
representation Stage C optimizes over: a uniformly spaced closed reference
line with the distance from each node to the left and right boundary.

Nothing here imports ROS. Coordinates share one planar frame (meters).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.interpolate import CubicSpline

from ..types import Cone, ConeColor


class CorridorError(ValueError):
    """Raised when map or corridor data is inconsistent or unsupported."""


def signed_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def order_ring(points: np.ndarray, maximum_gap_m: float) -> np.ndarray:
    """Order unordered cones into a closed ring (nearest-neighbor chain).

    Raises ``CorridorError`` when the chain skips a cone (gap above
    ``maximum_gap_m``) or fails to close: this is the loop-closure gate.
    """

    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 6:
        raise CorridorError("a closed boundary needs at least 6 cones")
    remaining = list(range(1, len(pts)))
    order = [0]
    while remaining:
        last = pts[order[-1]]
        distances = np.linalg.norm(pts[remaining] - last, axis=1)
        pick = int(np.argmin(distances))
        if distances[pick] > maximum_gap_m:
            raise CorridorError("boundary_chain_gap_exceeds_limit")
        order.append(remaining.pop(pick))
    ring = pts[order]
    if np.linalg.norm(ring[0] - ring[-1]) > maximum_gap_m:
        raise CorridorError("boundary_ring_not_closed")
    return ring


@dataclass(frozen=True)
class TrackMap:
    """Closed left/right boundary rings in direction of travel."""

    left_xy: np.ndarray
    right_xy: np.ndarray
    frame_id: str = "map"

    def __post_init__(self) -> None:
        left = np.asarray(self.left_xy, dtype=float)
        right = np.asarray(self.right_xy, dtype=float)
        for name, ring in (("left", left), ("right", right)):
            if ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 6:
                raise CorridorError(f"{name} boundary must be an (M>=6, 2) ring")
            if not np.isfinite(ring).all():
                raise CorridorError(f"{name} boundary has non-finite values")
        area_left, area_right = signed_area(left), signed_area(right)
        if area_left * area_right <= 0.0:
            raise CorridorError("boundary rings have opposite winding")
        # Driving CCW (positive area) means the left ring is the inner ring.
        inner_is_left = abs(area_left) < abs(area_right)
        if (area_left > 0.0) != inner_is_left:
            raise CorridorError("left/right rings are swapped for the travel direction")
        if not self.frame_id:
            raise CorridorError("frame_id must be non-empty")
        object.__setattr__(self, "left_xy", left)
        object.__setattr__(self, "right_xy", right)


def build_track_map(
    cones: Sequence[Cone],
    maximum_cone_gap_m: float = 6.0,
    frame_id: str = "map",
) -> TrackMap:
    """Build a closed map from blue (left) / yellow (right) cones.

    Colors are required here: this is the post-SLAM, color-resolved map, not
    Stage A's noisy local observation. Direction of travel is inferred from
    ring areas (left boundary is the inner ring when driving CCW).
    """

    blue = np.asarray([(c.x, c.y) for c in cones if c.color is ConeColor.BLUE], float)
    yellow = np.asarray([(c.x, c.y) for c in cones if c.color is ConeColor.YELLOW], float)
    if len(blue) == 0 or len(yellow) == 0:
        raise CorridorError("closed map needs blue and yellow boundary cones")
    left = order_ring(blue, maximum_cone_gap_m)
    right = order_ring(yellow, maximum_cone_gap_m)
    area_left, area_right = signed_area(left), signed_area(right)
    ccw = abs(area_left) < abs(area_right)  # left (blue) inner => counter-clockwise
    if (area_left > 0.0) != ccw:
        left = left[::-1]
    if (area_right > 0.0) != ccw:
        right = right[::-1]
    return TrackMap(left, right, frame_id)


def ray_distance(
    origins: np.ndarray, directions: np.ndarray, ring: np.ndarray
) -> np.ndarray:
    """Nearest forward intersection distance of rays with a closed polyline."""

    edge = np.roll(ring, -1, axis=0) - ring
    denominator = (
        directions[:, None, 0] * edge[None, :, 1]
        - directions[:, None, 1] * edge[None, :, 0]
    )
    delta = ring[None, :, :] - origins[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (
            delta[..., 0] * edge[None, :, 1] - delta[..., 1] * edge[None, :, 0]
        ) / denominator
        u = (
            delta[..., 0] * directions[:, None, 1]
            - delta[..., 1] * directions[:, None, 0]
        ) / denominator
    hit = (np.abs(denominator) > 1e-12) & (t > 1e-9) & (u >= -1e-9) & (u <= 1.0 + 1e-9)
    return np.where(hit, t, np.inf).min(axis=1)


def periodic_unit_normals(points: np.ndarray) -> np.ndarray:
    """Left-pointing unit normals of a closed node ring (central differences)."""

    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    if np.any(norm < 1e-9):
        raise CorridorError("degenerate reference line")
    tangent = tangent / norm
    return np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)


def resample_closed(points: np.ndarray, spacing_m: float) -> tuple[np.ndarray, float]:
    """Resample a closed polyline at ~uniform arc length via a periodic spline."""

    closed = np.vstack([points, points[:1]])
    chord = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    t = np.concatenate(([0.0], np.cumsum(chord)))
    spline = CubicSpline(t, closed, bc_type="periodic")
    fine_t = np.linspace(0.0, t[-1], max(2000, 20 * len(points)), endpoint=False)
    fine = spline(fine_t)
    seg = np.linalg.norm(np.diff(np.vstack([fine, fine[:1]]), axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(seg)))
    length = float(arc[-1])
    count = max(8, int(round(length / spacing_m)))
    targets = np.linspace(0.0, length, count, endpoint=False)
    param = np.interp(targets, arc, np.concatenate((fine_t, [t[-1]])))
    return spline(param), length


def distance_to_ring(points: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Distance from each point to a closed polyline."""

    edge = np.roll(ring, -1, axis=0) - ring
    length2 = np.maximum(np.sum(edge * edge, axis=1), 1e-12)
    rel = points[:, None, :] - ring[None, :, :]
    u = np.clip(np.sum(rel * edge[None], axis=2) / length2[None], 0.0, 1.0)
    nearest = ring[None] + u[..., None] * edge[None]
    return np.linalg.norm(points[:, None, :] - nearest, axis=2).min(axis=1)


@dataclass(frozen=True)
class TrackCorridor:
    """Closed reference line with measured distances to both boundaries.

    * ``xy[i]``: reference node (uniformly spaced; first node not repeated).
    * ``s_m[i]``: arc length of node ``i``; ``length_m`` is the lap perimeter.
    * ``left_m[i]`` / ``right_m[i]``: distance from the node along the left /
      right unit normal to the boundary *cone line* (raw, before vehicle or
      cone clearance). Stage C subtracts clearances itself.
    * ``left_boundary_xy`` / ``right_boundary_xy``: closed cone rings used for
      dense footprint verification.
    """

    s_m: np.ndarray
    xy: np.ndarray
    left_m: np.ndarray
    right_m: np.ndarray
    length_m: float
    left_boundary_xy: np.ndarray
    right_boundary_xy: np.ndarray
    frame_id: str = "map"
    source: str = "track_map"
    closed: bool = True

    def __post_init__(self) -> None:
        for name in (
            "s_m", "xy", "left_m", "right_m", "left_boundary_xy", "right_boundary_xy",
        ):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=float))
        self.validate()

    @property
    def normals(self) -> np.ndarray:
        return periodic_unit_normals(self.xy)

    @property
    def node_count(self) -> int:
        return len(self.xy)

    def validate(
        self, minimum_width_m: float = 1.0, consistency_tol_m: float = 0.05
    ) -> None:
        n = len(self.xy)
        if not self.closed:
            raise CorridorError("open corridors are not supported by the global optimizer")
        if self.xy.ndim != 2 or self.xy.shape[1] != 2 or n < 8:
            raise CorridorError("corridor needs >= 8 reference nodes of shape (N, 2)")
        for name in ("s_m", "left_m", "right_m"):
            if getattr(self, name).shape != (n,):
                raise CorridorError(f"{name} must have one entry per node")
        arrays = (
            self.s_m, self.xy, self.left_m, self.right_m,
            self.left_boundary_xy, self.right_boundary_xy,
        )
        if not all(np.isfinite(a).all() for a in arrays) or not math.isfinite(self.length_m):
            raise CorridorError("corridor contains non-finite values")
        if np.any(np.diff(self.s_m) <= 0.0) or self.s_m[0] != 0.0:
            raise CorridorError("s_m must start at 0 and strictly increase")
        if self.length_m <= self.s_m[-1]:
            raise CorridorError("length_m must exceed the last node station (closed lap)")
        if np.any(self.left_m <= 0.0) or np.any(self.right_m <= 0.0):
            raise CorridorError("boundary distances must be positive")
        if np.any(self.left_m + self.right_m < minimum_width_m):
            raise CorridorError("track narrower than minimum width")
        chord = np.linalg.norm(np.roll(self.xy, -1, axis=0) - self.xy, axis=1)
        step = np.diff(np.concatenate((self.s_m, [self.length_m])))
        if np.any(chord > 1.1 * step) or np.any(chord < 0.5 * step):
            raise CorridorError("s_m is inconsistent with reference node geometry")
        for ring in (self.left_boundary_xy, self.right_boundary_xy):
            if ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 6:
                raise CorridorError("boundary rings must be (M>=6, 2)")
        normals = self.normals
        for side, dist, ring in (
            (1.0, self.left_m, self.left_boundary_xy),
            (-1.0, self.right_m, self.right_boundary_xy),
        ):
            probe = self.xy + side * dist[:, None] * normals
            if np.any(distance_to_ring(probe, ring) > consistency_tol_m):
                raise CorridorError("boundary distances do not match the boundary rings")


def build_corridor(
    track_map: TrackMap,
    node_spacing_m: float = 1.0,
    recenter_iterations: int = 5,
) -> TrackCorridor:
    """Derive a validated centered reference line and boundary distances.

    The reference starts as the arc-fraction midpoint of the two rings, then is
    re-centered: boundary distances are ray-cast along the reference normals and
    each node moves to the midpoint. Rays that miss a boundary are rejected.
    """

    left, right = track_map.left_xy, track_map.right_xy
    start = int(np.argmin(np.linalg.norm(right - left[0], axis=1)))
    right = np.roll(right, -start, axis=0)

    def fractions(ring: np.ndarray) -> tuple[np.ndarray, float]:
        closed = np.vstack([ring, ring[:1]])
        arc = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1)))
        )
        return arc / arc[-1], float(arc[-1])

    lf, left_len = fractions(left)
    rf, right_len = fractions(right)
    count = max(16, int(round(0.5 * (left_len + right_len) / node_spacing_m)))
    grid = np.linspace(0.0, 1.0, count, endpoint=False)
    lclosed = np.vstack([left, left[:1]])
    rclosed = np.vstack([right, right[:1]])
    lp = np.stack([np.interp(grid, lf, lclosed[:, k]) for k in range(2)], axis=1)
    rp = np.stack([np.interp(grid, rf, rclosed[:, k]) for k in range(2)], axis=1)
    reference, length = resample_closed(0.5 * (lp + rp), node_spacing_m)

    def cast(ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        normals = periodic_unit_normals(ref)
        left_d = ray_distance(ref, normals, left)
        right_d = ray_distance(ref, -normals, right)
        if not (np.isfinite(left_d).all() and np.isfinite(right_d).all()):
            raise CorridorError(
                "reference normal misses a boundary; map is not a valid corridor"
            )
        return normals, left_d, right_d

    for _ in range(max(1, recenter_iterations)):
        normals, left_d, right_d = cast(reference)
        reference, length = resample_closed(
            reference + normals * (0.5 * (left_d - right_d))[:, None], node_spacing_m
        )
    _, left_d, right_d = cast(reference)
    s = (length / len(reference)) * np.arange(len(reference))
    return TrackCorridor(
        s_m=s,
        xy=reference,
        left_m=left_d,
        right_m=right_d,
        length_m=length,
        left_boundary_xy=left,
        right_boundary_xy=right,
        frame_id=track_map.frame_id,
        source="track_map_raycast",
    )
