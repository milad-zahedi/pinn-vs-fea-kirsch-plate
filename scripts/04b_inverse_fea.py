"""Step 4b: the classic route for the same inverse problem: FEA inside an optimizer.

scipy.optimize.least_squares over (log E, nu); each residual evaluation is one FEA solve
(T6 elements, h = a/8, straight-sided mesh so the displacements can be probed at any point).
Same 16 measurement points, same noise, same starting guess as the PINN.
Output: results/inverse_fea.json (one entry per noise level)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

from kirsch.fea import make_mesh, solve_fea  # noqa: E402
from kirsch.inverse_data import E_INIT, NOISE_LEVELS, NU_INIT, measurements  # noqa: E402
from kirsch.paths import results_dir  # noqa: E402
from kirsch.problem import A, E, NU  # noqa: E402


def identify(mesh, noise: float) -> dict:
    pts, ux, uy = measurements(noise)
    scale = np.abs(np.r_[ux, uy]).max()
    state = {"n_eval": 0, "probes": None}

    def resid(q):
        state["n_eval"] += 1
        sol = solve_fea(mesh, p=2, e=np.exp(q[0]), nu=q[1])
        (u1, b1), (u2, _) = sol["basis"].split(sol["u"])
        if state["probes"] is None:
            state["probes"] = b1.probes(pts.T)
        P = state["probes"]
        return np.r_[P @ u1 - ux, P @ u2 - uy] / scale

    t0 = time.perf_counter()
    r = least_squares(resid, x0=[np.log(E_INIT), NU_INIT],
                      bounds=([np.log(1e3), 0.0], [np.log(1e7), 0.499]), x_scale=[1.0, 0.1])
    t = time.perf_counter() - t0
    e_fit, nu_fit = float(np.exp(r.x[0])), float(r.x[1])
    return {"noise": noise, "E_GPa": e_fit / 1000, "nu": nu_fit,
            "E_err_pct": 100 * (e_fit - E) / E, "nu_err_pct": 100 * (nu_fit - NU) / NU,
            "n_fea_solves": state["n_eval"], "t_s": t, "mesh_elements": mesh.nelements}


def main() -> None:
    mesh = make_mesh(A / 8, order=1)   # straight-sided mesh (needed for probing)
    solve_fea(mesh, p=2)               # warm-up
    out = []
    for noise in NOISE_LEVELS:
        row = identify(mesh, noise)
        print(row)
        out.append(row)
    with open(results_dir() / "inverse_fea.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
