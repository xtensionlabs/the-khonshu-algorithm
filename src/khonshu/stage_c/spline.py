"""Periodic cubic-spline derivative operators and discrete curvature.

A closed path through nodes ``p_i`` is a C2 periodic cubic spline in a
parameter ``t`` whose spacing ``h_i`` is the chord length between nodes. The
first and second derivatives at the nodes are *linear* in the node
coordinates (``D1 @ x``, ``D2 @ x``), which is what makes the minimum-curvature
problem a sequence of quadratic programs (Heilmeier et al., 2020).
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def chord_spacing(points: np.ndarray) -> np.ndarray:
    """Chord lengths ``h_i = |p_{i+1} - p_i|`` of a closed node ring."""

    return np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)


def periodic_derivative_matrices(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return dense ``(D1, D2)`` giving node first/second derivatives.

    ``h`` holds the parameter spacing ``t_{i+1} - t_i`` for every node,
    including the wrap-around interval.
    """

    h = np.asarray(h, dtype=float)
    n = len(h)
    if n < 3 or np.any(h <= 0.0) or not np.isfinite(h).all():
        raise ValueError("periodic spline needs >= 3 nodes and positive spacing")
    h_prev = np.roll(h, 1)
    idx = np.arange(n)
    a = np.zeros((n, n))
    b = np.zeros((n, n))
    a[idx, (idx - 1) % n] += h_prev / 6.0
    a[idx, idx] += (h_prev + h) / 3.0
    a[idx, (idx + 1) % n] += h / 6.0
    b[idx, (idx + 1) % n] += 1.0 / h
    b[idx, idx] += -1.0 / h - 1.0 / h_prev
    b[idx, (idx - 1) % n] += 1.0 / h_prev
    # The cyclic spline system is symmetric positive definite.
    d2 = sla.cho_solve(sla.cho_factor(a), b)
    shift = np.zeros((n, n))
    shift[idx, (idx + 1) % n] = 1.0
    e = -np.diag(1.0 / h)
    e[idx, (idx + 1) % n] += 1.0 / h
    d1 = e - (h / 6.0)[:, None] * (2.0 * d2 + shift @ d2)
    return d1, d2


def spline_system_condition(h: np.ndarray) -> float:
    """2-norm condition number of the cyclic tridiagonal spline system."""

    n = len(h)
    h_prev = np.roll(h, 1)
    idx = np.arange(n)
    a = np.zeros((n, n))
    a[idx, (idx - 1) % n] += h_prev / 6.0
    a[idx, idx] += (h_prev + h) / 3.0
    a[idx, (idx + 1) % n] += h / 6.0
    eigenvalues = sla.eigvalsh(a)
    return float(eigenvalues[-1] / eigenvalues[0])


def curvature_and_jacobian(
    points: np.ndarray,
    normals: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Node curvature of a closed spline and its Jacobian w.r.t. node offsets.

    Curvature is ``(x'y'' - y'x'') / (x'^2 + y'^2)^{3/2}`` (positive = left).
    The Jacobian is the full first-order derivative with respect to lateral
    perturbations ``delta_i`` that move node ``i`` along ``normals[i]``.
    """

    x, y = points[:, 0], points[:, 1]
    xp, yp = d1 @ x, d1 @ y
    xpp, ypp = d2 @ x, d2 @ y
    numerator = xp * ypp - yp * xpp
    speed2 = xp * xp + yp * yp
    speed = np.sqrt(speed2)
    kappa = numerator / speed**3
    nx, ny = normals[:, 0], normals[:, 1]
    d1nx, d1ny = d1 * nx[None, :], d1 * ny[None, :]
    d2nx, d2ny = d2 * nx[None, :], d2 * ny[None, :]
    d_num = (
        ypp[:, None] * d1nx
        + xp[:, None] * d2ny
        - xpp[:, None] * d1ny
        - yp[:, None] * d2nx
    )
    d_speed2 = 2.0 * (xp[:, None] * d1nx + yp[:, None] * d1ny)
    jac = d_num / (speed**3)[:, None] - (1.5 * numerator / speed**5)[:, None] * d_speed2
    return kappa, jac
