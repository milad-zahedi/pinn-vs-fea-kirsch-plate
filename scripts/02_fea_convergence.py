"""Step 2: FEA mesh-convergence series (gmsh + scikit-fem), linear (T3) and quadratic (T6)
triangles, 9 mesh sizes each (h_hole = a/2 ... a/32).

Timing: wall clock of mesh generation and of (assembly + solve), best of 3 repeats, after one
warm-up run (Python import and first-call costs excluded).
Outputs:
  results/fea_convergence.csv
  results/fea_line_<T3|T6>_h<k>.csv   projected nodal sxx along x = 0
  results/ref_quadrature.npz          quadrature points/weights of the finest T6 mesh
                                      (used to integrate the PINN errors the same way)
"""
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from kirsch.fea import kt_and_line, make_mesh, solve_fea, stresses_qp  # noqa: E402
from kirsch.metrics import field_errors  # noqa: E402
from kirsch.paths import results_dir  # noqa: E402
from kirsch.problem import A, KT_EXACT  # noqa: E402

H_FACTORS = [2, 3, 4, 6, 8, 12, 16, 24, 32]   # h_hole = a / factor
REPEATS = 3


def main() -> None:
    res = results_dir()
    solve_fea(make_mesh(A / 4, order=2), p=2)   # warm-up
    solve_fea(make_mesh(A / 4, order=1), p=1)

    rows = []
    for p in (1, 2):
        for k in H_FACTORS:
            h = A / k
            t_mesh, t_solve = np.inf, np.inf
            for _ in range(REPEATS):
                t0 = time.perf_counter()
                mesh = make_mesh(h, order=p)
                t_mesh = min(t_mesh, time.perf_counter() - t0)
                sol = solve_fea(mesh, p=p)
                t_solve = min(t_solve, sol["t_solve"])
            q = stresses_qp(sol)
            eu, es = field_errors(q["x"], q["y"], q["w"], q["ux"], q["uy"], q["sxx"], q["syy"], q["sxy"])
            kt, ly, ls = kt_and_line(sol)
            tag = f"T{3 if p == 1 else 6}_h{k}"
            rows.append({"element": "T3 (linear)" if p == 1 else "T6 (quadratic)", "h_hole_mm": h,
                         "n_elements": mesh.nelements, "n_dof": sol["ndof"],
                         "Kt": kt, "Kt_err_pct": 100 * (kt - KT_EXACT) / KT_EXACT,
                         "relL2_u": eu, "relL2_sigma": es,
                         "t_mesh_s": t_mesh, "t_solve_s": t_solve, "t_total_s": t_mesh + t_solve})
            np.savetxt(res / f"fea_line_{tag}.csv", np.c_[ly, ls], delimiter=",",
                       header="y_mm,sxx_fea_MPa", comments="")
            print(tag, {k2: (round(v, 5) if isinstance(v, float) else v) for k2, v in rows[-1].items()})
            if p == 2 and k == H_FACTORS[-1]:
                np.savez(res / "ref_quadrature.npz", x=q["x"].ravel(), y=q["y"].ravel(), w=q["w"].ravel())

    with open(res / "fea_convergence.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
