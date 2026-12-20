"""Error measures, integrated with quadrature weights (same rule for FEA and PINN)."""
from __future__ import annotations

import numpy as np

from .exact import kirsch_disp, kirsch_stress


def rel_l2(err_sq_int: float, ref_sq_int: float) -> float:
    return float(np.sqrt(err_sq_int / ref_sq_int))


def field_errors(xq, yq, wq, ux, uy, sxx, syy, sxy) -> tuple[float, float]:
    """Relative L2 errors of the displacement vector and of the stress tensor
    (3 components, shear counted twice) against the exact Kirsch field."""
    ex, ey = kirsch_disp(xq, yq)
    exx, eyy, exy = kirsch_stress(xq, yq)
    eu = np.sum(wq * ((ux - ex) ** 2 + (uy - ey) ** 2))
    ru = np.sum(wq * (ex ** 2 + ey ** 2))
    es = np.sum(wq * ((sxx - exx) ** 2 + (syy - eyy) ** 2 + 2 * (sxy - exy) ** 2))
    rs = np.sum(wq * (exx ** 2 + eyy ** 2 + 2 * exy ** 2))
    return rel_l2(eu, ru), rel_l2(es, rs)


def rel_l2_sigma_vs(q: dict, sxx, syy, sxy) -> float:
    """Relative L2 error of a stress field against a reference given at quadrature points
    (dict with keys w, sxx, syy, sxy)."""
    es = np.sum(q["w"] * ((sxx - q["sxx"]) ** 2 + (syy - q["syy"]) ** 2 + 2 * (sxy - q["sxy"]) ** 2))
    rs = np.sum(q["w"] * (q["sxx"] ** 2 + q["syy"] ** 2 + 2 * q["sxy"] ** 2))
    return float(np.sqrt(es / rs))
