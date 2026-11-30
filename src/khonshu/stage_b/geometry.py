"""Validation and distance parameterization for a Stage A trajectory."""

from __future__ import annotations

import numpy as np

from ..types import Trajectory


class GeometryError(ValueError):
    """Raised when a valid trajectory has unusable geometry."""


def prepare_geometry(
    trajectory: Trajectory, minimum_segment_length_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cumulative geometric distance, XY coordinates, and curvature.

    Stage A's path samples are preserved. Distance is recomputed from the
    sampled geometry so the longitudinal dynamics passes use meters traveled.
    """

    if not trajectory.valid or trajectory.emergency_stop:
        raise GeometryError("stage_a_stop")
    if len(trajectory.points) < 2:
        raise GeometryError("insufficient_trajectory_points")

    source_s = np.asarray([point.s_m for point in trajectory.points], dtype=float)
    xy = np.asarray([(point.x, point.y) for point in trajectory.points], dtype=float)
    curvature = np.asarray(
        [point.curvature_per_m for point in trajectory.points], dtype=float
    )
    if not np.isfinite(source_s).all() or not np.isfinite(xy).all():
        raise GeometryError("non_finite_trajectory_geometry")
    if not np.isfinite(curvature).all():
        raise GeometryError("non_finite_curvature")
    if np.any(np.diff(source_s) <= 0.0):
        raise GeometryError("non_increasing_trajectory_distance")

    segment_lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    if not np.isfinite(segment_lengths).all() or np.any(
        segment_lengths <= minimum_segment_length_m
    ):
        raise GeometryError("duplicate_or_degenerate_path_points")
    distance = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    return distance, xy, curvature
