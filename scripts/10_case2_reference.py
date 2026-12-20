"""Case 2, step 1: ground truth with the TRUE load, and the synthetic rosette readings.

- Reference peak sigma_xx(0, a) from curved T6 meshes h = a/16, a/24, a/32 (convergence check).
- Reference stresses at the quadrature points of the finest curved mesh (for field errors).
- Reference field on a regular grid (straight-sided T6 mesh h = a/32, probed) for the figures.
- 12 rosette readings (stresses at the gauge points) + Gaussian noise (1 MPa, fixed seed).
Outputs: results/case2/reference.json
         results/case2/reference_grid.npz        grid field, line x = 0, sensors, readings
         results/case2/reference_quadrature.npz  reference stresses at quadrature points
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from kirsch.case2 import NOISE_MPA, SENSOR_SEED, mean_load, p_true, plot_grid, sensor_points  # noqa: E402
from kirsch.fea import kt_and_line, make_mesh, probe_stress, solve_fea, stresses_qp  # noqa: E402
from kirsch.paths import results_dir  # noqa: E402
from kirsch.problem import A, S  # noqa: E402


def main() -> None:
    out = results_dir("case2")
    conv = []
    for k in (16, 24, 32):
        sol = solve_fea(make_mesh(A / k, order=2), p=2, load=p_true)
        kt, ly, ls = kt_and_line(sol)
        conv.append({"h_hole_mm": A / k, "peak_MPa": kt * S})
        print(conv[-1])
    q = stresses_qp(sol)
    np.savez_compressed(out / "reference_quadrature.npz",
                        **{k: q[k].ravel() for k in ("x", "y", "w", "sxx", "syy", "sxy")})

    straight = solve_fea(make_mesh(A / 32, order=1), p=2, load=p_true)
    _, _, pts, inside = plot_grid()
    grid = np.full((pts.shape[0], 3), np.nan)
    grid[inside] = np.c_[probe_stress(straight, pts[inside])]
    sp = sensor_points()
    clean = np.c_[probe_stress(straight, sp)]
    rng = np.random.default_rng(SENSOR_SEED)
    meas = clean + NOISE_MPA * rng.standard_normal(clean.shape)
    np.savez_compressed(out / "reference_grid.npz", grid_s=grid.astype(np.float32), grid_inside=inside,
                        line_y=ly, line_sxx=ls, sensors=sp, sens_clean=clean, sens_meas=meas)

    info = {"peak_ref_MPa": conv[-1]["peak_MPa"], "convergence": conv, "mean_load_MPa": mean_load(),
            "p_true": "S*(0.4+1.6*exp(-(y/12.5)^2))", "noise_MPa": NOISE_MPA, "n_rosettes": len(sp)}
    with open(out / "reference.json", "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
