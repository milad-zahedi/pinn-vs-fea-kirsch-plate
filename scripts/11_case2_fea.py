"""Case 2, step 2: what classic FEA can do when the load is unknown.

All on one T6 mesh (h = a/16, straight-sided so the sensors can be probed). The problem is
linear, so fitting a load made of N shape functions = N FEA solves + linear least squares.
  A  FEA, engineer's guess: uniform load with the correct total force (load cell known)
  B  FEA + fit: uniform load, amplitude fitted to the 12 rosettes (1 unknown)
  C  FEA + fit: polynomial load c0 + c1 (y/L)^2 + c2 (y/L)^4 (3 unknowns)
  D  FEA + fit: 10 piecewise-constant strips along the edge (10 unknowns)
Needs results/case2/reference.json and reference_grid.npz (scripts/10_case2_reference.py).
Outputs: results/case2/fea.json, results/case2/fea_fields.npz (grid stress fields)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from kirsch.case2 import mean_load, plot_grid  # noqa: E402
from kirsch.fea import kt_and_line, make_mesh, probe_stress, solve_fea  # noqa: E402
from kirsch.paths import require, results_dir  # noqa: E402
from kirsch.problem import A, L, S  # noqa: E402


def main() -> None:
    out = results_dir("case2")
    how = "python scripts/10_case2_reference.py"
    ref = np.load(require(out / "reference_grid.npz", how))
    peak_ref = json.load(open(require(out / "reference.json", how)))["peak_ref_MPa"]
    sp, meas = ref["sensors"], ref["sens_meas"]
    _, _, pts, inside = plot_grid()
    mesh = make_mesh(A / 16, order=1)
    solve_fea(mesh, p=2, load=lambda y: S + 0 * y)   # warm-up

    def unit_response(f):
        """Peak, sensor stresses and grid field for one load shape function."""
        sol = solve_fea(mesh, p=2, load=f)
        kt, _, _ = kt_and_line(sol)
        return kt * S, np.c_[probe_stress(sol, sp)].ravel(), np.c_[probe_stress(sol, pts[inside])]

    def fit(funcs):
        t0 = time.perf_counter()
        resp = [unit_response(f) for f in funcs]
        G = np.stack([r[1] for r in resp], axis=1)
        c, *_ = np.linalg.lstsq(G, meas.ravel(), rcond=None)
        t = time.perf_counter() - t0
        peak = float(sum(ci * r[0] for ci, r in zip(c, resp)))
        field = sum(ci * r[2] for ci, r in zip(c, resp))
        misfit = float(np.sqrt(np.mean((G @ c - meas.ravel()) ** 2)))
        return dict(peak=peak, field=field, t=t, n=len(funcs), misfit=misfit)

    cases = {}
    t0 = time.perf_counter()
    pm = mean_load()
    pk, _, fld = unit_response(lambda y: pm + 0 * y)
    cases["A_guess_uniform"] = dict(peak=pk, field=fld, t=time.perf_counter() - t0, n=1, misfit=None,
                                    label="FEA, guessed uniform load (right total force)")
    cases["B_fit_uniform"] = dict(fit([lambda y: S + 0 * y]),
                                  label="FEA + fit, uniform load (1 unknown)")
    cases["C_fit_poly"] = dict(fit([lambda y: S + 0 * y, lambda y: S * (y / L) ** 2, lambda y: S * (y / L) ** 4]),
                               label="FEA + fit, polynomial load (3 unknowns)")
    edges = np.linspace(0, L, 11)
    strips = [(lambda y, lo=lo, hi=hi: S * ((y >= lo) & (y < hi + 1e-9 * (hi == L))))
              for lo, hi in zip(edges[:-1], edges[1:])]
    cases["D_fit_strips"] = dict(fit(strips), label="FEA + fit, 10 strip loads (10 unknowns)")

    res, fields = {}, {}
    for k, v in cases.items():
        res[k] = {"label": v["label"], "peak_MPa": v["peak"],
                  "peak_err_pct": 100 * (v["peak"] - peak_ref) / peak_ref,
                  "time_s": v["t"], "fea_solves": v["n"], "sensor_rms_misfit_MPa": v["misfit"]}
        g = np.full((pts.shape[0], 3), np.nan)
        g[inside] = v["field"]
        fields[k] = g.astype(np.float32)
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in res[k].items()})
    res["peak_ref_MPa"] = peak_ref
    with open(out / "fea.json", "w") as f:
        json.dump(res, f, indent=2)
    np.savez_compressed(out / "fea_fields.npz", **fields)


if __name__ == "__main__":
    main()
