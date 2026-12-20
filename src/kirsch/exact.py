"""Closed-form Kirsch solution (infinite plate with a circular hole, uniaxial tension).

The functions accept an array module ``xp`` (numpy or torch), so the PINN can use the
same formulas inside its loss.
"""
from __future__ import annotations

import numpy as np

from .problem import A, E, L, NU, S


def kirsch_stress(x, y, xp=np, a: float = A, s: float = S):
    """Exact Cartesian stresses (sxx, syy, sxy) [MPa] at (x, y) [mm]."""
    r2 = x * x + y * y
    th = xp.arctan2(y, x)
    c2, c4, s2, s4 = xp.cos(2 * th), xp.cos(4 * th), xp.sin(2 * th), xp.sin(4 * th)
    a2r2 = a * a / r2
    a4r4 = a2r2 * a2r2
    sxx = s * (1 - a2r2 * (1.5 * c2 + c4) + 1.5 * a4r4 * c4)
    syy = s * (-a2r2 * (0.5 * c2 - c4) - 1.5 * a4r4 * c4)
    sxy = s * (-a2r2 * (0.5 * s2 + s4) + 1.5 * a4r4 * s4)
    return sxx, syy, sxy


def kirsch_disp(x, y, xp=np, a: float = A, s: float = S, e: float = E, nu: float = NU):
    """Exact displacements (ux, uy) [mm], plane stress. Zero on the symmetry lines."""
    mu = e / (2 * (1 + nu))
    kap = (3 - nu) / (1 + nu)
    r = xp.sqrt(x * x + y * y)
    th = xp.arctan2(y, x)
    c2, s2 = xp.cos(2 * th), xp.sin(2 * th)
    ur = s / (4 * mu) * (r * ((kap - 1) / 2 + c2) + a * a / r * (1 + (1 + kap) * c2)
                         - a ** 4 / r ** 3 * c2)
    ut = s / (4 * mu) * ((1 - kap) * a * a / r - r - a ** 4 / r ** 3) * s2
    ct, st = xp.cos(th), xp.sin(th)
    return ur * ct - ut * st, ur * st + ut * ct


def self_checks(n: int = 4000, h: float = 1e-4, seed: int = 0) -> dict:
    """Numerical checks of the exact solution with central finite differences.

    - equilibrium residual of the stress field
    - Hooke's law (plane stress): strains from the displacements vs strains from the stresses
    - boundary conditions: traction-free hole, symmetry lines
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, L, n)
    y = rng.uniform(0, L, n)
    keep = np.hypot(x, y) > 1.05 * A
    x, y = x[keep], y[keep]

    def d(f, comp, wrt):
        if wrt == "x":
            return (f(x + h, y)[comp] - f(x - h, y)[comp]) / (2 * h)
        return (f(x, y + h)[comp] - f(x, y - h)[comp]) / (2 * h)

    sxx, syy, sxy = kirsch_stress(x, y)
    eq1 = d(kirsch_stress, 0, "x") + d(kirsch_stress, 2, "y")
    eq2 = d(kirsch_stress, 2, "x") + d(kirsch_stress, 1, "y")
    exx = d(kirsch_disp, 0, "x")
    eyy = d(kirsch_disp, 1, "y")
    gxy = d(kirsch_disp, 0, "y") + d(kirsch_disp, 1, "x")
    exx_h = (sxx - NU * syy) / E
    eyy_h = (syy - NU * sxx) / E
    gxy_h = 2 * (1 + NU) * sxy / E
    strain_scale = S / E

    th = np.linspace(0, np.pi / 2, 200)
    hs = kirsch_stress(A * np.cos(th), A * np.sin(th))
    nx, ny = -np.cos(th), -np.sin(th)
    t_hole = max(np.abs(hs[0] * nx + hs[2] * ny).max(), np.abs(hs[2] * nx + hs[1] * ny).max())

    ys = np.linspace(A, L, 100)
    xs = np.linspace(A, L, 100)
    return {
        "equilibrium_residual_max_MPa_per_mm": float(max(np.abs(eq1).max(), np.abs(eq2).max())),
        "hooke_strain_mismatch_rel": float(max(np.abs(exx - exx_h).max(), np.abs(eyy - eyy_h).max(),
                                               np.abs(gxy - gxy_h).max()) / strain_scale),
        "hole_traction_max_MPa": float(t_hole),
        "ux_on_x0_max_mm": float(np.abs(kirsch_disp(np.zeros_like(ys), ys)[0]).max()),
        "uy_on_y0_max_mm": float(np.abs(kirsch_disp(xs, np.zeros_like(xs))[1]).max()),
        "sxy_on_symmetry_max_MPa": float(max(np.abs(kirsch_stress(np.zeros_like(ys), ys)[2]).max(),
                                             np.abs(kirsch_stress(xs, np.zeros_like(xs))[2]).max())),
        "Kt_exact": float(kirsch_stress(0.0, A)[0] / S),
        "sxx_at_top_edge_x0_MPa": float(kirsch_stress(0.0, L)[0]),
        "ux_max_mm": float(kirsch_disp(L, 0.0)[0]),
    }
