"""Problem data for the Kirsch benchmark.

Units: mm, MPa (N/mm^2). Quarter model, plane stress, uniaxial tension S along x.
Domain: square [0, L] x [0, L] minus the quarter disk r < a.
Symmetry: ux = 0, txy = 0 on x = 0; uy = 0, txy = 0 on y = 0. The hole is traction free.
Case 1 (forward and inverse): the exact Kirsch field is applied as traction on x = L and
y = L, so the infinite-plate solution is exact for this finite domain too.
"""
from __future__ import annotations

import numpy as np

A = 10.0          # hole radius [mm]
L = 50.0          # half width of the plate [mm] (L / a = 5)
S = 100.0         # remote stress [MPa]
E = 210000.0      # Young's modulus [MPa] (steel)
NU = 0.3          # Poisson's ratio
KT_EXACT = 3.0    # sigma_xx(0, a) / S for the Kirsch solution


def line_above_hole(n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Points on x = 0 from the hole edge (y = a) to the top edge (y = L)."""
    y = np.linspace(A, L, n)
    return np.zeros_like(y), y


def trapezoid(f: np.ndarray, x: np.ndarray) -> float:
    """Trapezoidal rule (same result as numpy.trapz, independent of the numpy version)."""
    f, x = np.asarray(f, float), np.asarray(x, float)
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(x)))
