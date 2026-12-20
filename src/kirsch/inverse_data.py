"""Synthetic measurements for the inverse problem (shared by the PINN and the FEA baseline).

16 points scattered in the plate (r >= 1.2 a). Displacements (ux, uy) from the exact Kirsch
solution with the true E = 210 GPa, nu = 0.3, plus optional Gaussian noise with
std = noise * RMS of the measured displacement components (fixed seeds).
Starting guess for both methods: E = 100 GPa, nu = 0.2.
"""
from __future__ import annotations

import numpy as np

from .exact import kirsch_disp
from .problem import A, L

N_POINTS = 16
E_INIT = 100000.0      # [MPa]
NU_INIT = 0.2
E0_SCALE = 200000.0    # unit scale for the PINN displacements only (not the answer)
NOISE_LEVELS = (0.0, 0.01, 0.05)


def measurements(noise: float = 0.0, seed: int = 1):
    """Return (points (16, 2) [mm], ux (16,), uy (16,)) [mm]."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < N_POINTS:
        p = rng.uniform(0, L, 2)
        if np.hypot(*p) >= 1.2 * A:
            pts.append(p)
    pts = np.array(pts)
    ux, uy = kirsch_disp(pts[:, 0], pts[:, 1])
    rms = np.sqrt(np.mean(np.r_[ux, uy] ** 2))
    nrng = np.random.default_rng(100 + seed)
    ux = ux + noise * rms * nrng.standard_normal(ux.shape)
    uy = uy + noise * rms * nrng.standard_normal(uy.shape)
    return pts, ux, uy
