"""Case 2: unknown load, 12 strain-gauge rosettes.

Same quarter plate (a = 10 mm, L = 50 mm, plane stress, steel). The hole and the top edge
are free. The right edge x = L carries a normal load p(y) that the analyst does NOT know:
    p(y) = S * (0.4 + 1.6 * exp(-(y / 12.5 mm)^2))   (load concentrated near y = 0)
Known to the analyst: geometry, material (E, nu), symmetry, free edges, and the readings of
12 rosettes (converted to stresses with Hooke's law) placed away from the hole (r >= 2 a),
with 1 MPa Gaussian measurement noise. Quantity of interest: peak stress sigma_xx(0, a).
Ground truth: fine T6 FEA with the true load (checked by mesh refinement).
"""
from __future__ import annotations

import numpy as np

from .problem import A, L, S, trapezoid

NOISE_MPA = 1.0
SENSOR_SEED = 7


def p_true(y):
    """True (hidden) normal load on the right edge x = L [MPa]."""
    return S * (0.4 + 1.6 * np.exp(-(y / (0.25 * L)) ** 2))


def mean_load() -> float:
    """Mean of p_true over the edge (= total force / L, a load-cell reading)."""
    y = np.linspace(0, L, 4001)
    return trapezoid(p_true(y), y) / L


def sensor_points() -> np.ndarray:
    """12 rosette positions [mm] (3 x 4 grid, all at r >= 2 a)."""
    xs, ys = [22.0, 34.0, 46.0], [4.0, 16.0, 28.0, 40.0]
    return np.array([[x, y] for x in xs for y in ys])


def plot_grid(n: int = 121):
    """Regular grid strictly inside the square, and a mask of the points outside the hole."""
    g = np.linspace(1e-6 * L, (1 - 1e-6) * L, n)
    X, Y = np.meshgrid(g, g)
    pts = np.c_[X.ravel(), Y.ravel()]
    inside = np.hypot(pts[:, 0], pts[:, 1]) >= 1.01 * A
    return X, Y, pts, inside
