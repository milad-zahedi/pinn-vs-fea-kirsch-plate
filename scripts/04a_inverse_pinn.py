"""Step 4a: inverse problem with a PINN: find E and nu from 16 measured displacement points.

One training run solves for the displacement/stress field AND the material constants.
Training: Adam (lr 1e-3, 2000 iterations) then L-BFGS (at most 12000 iterations).
Needs results/ref_quadrature.npz (scripts/02_fea_convergence.py) for the field errors.

Usage: python scripts/04a_inverse_pinn.py [--noise 0 0.01 0.05] [--quick]
   noise = fraction of the RMS measured displacement (default: all three levels, in sequence)
Outputs: results/inverse_pinn_n<noise>.json, results/inverse_pinn_n<noise>_history.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from kirsch import pinn as pc  # noqa: E402
from kirsch.inverse_data import E0_SCALE, E_INIT, NOISE_LEVELS, NU_INIT, measurements  # noqa: E402
from kirsch.paths import guard_quick_run, require, results_dir  # noqa: E402
from kirsch.problem import E, NU  # noqa: E402

FULL = dict(adam=2000, lbfgs=12000, every=500)
QUICK = dict(adam=200, lbfgs=100, every=50)


def run(noise: float, cfg: dict, quad, res: Path, quick: bool) -> None:
    pts, ux, uy = measurements(noise)
    model, e0, (log_e, nu_v) = pc.build(inverse=dict(points=pts, ux=ux, uy=uy, e0=E0_SCALE,
                                                     e_init=E_INIT, nu_init=NU_INIT))

    def current():
        return {"E_GPa": float(torch.exp(log_e)) * E0_SCALE / 1000, "nu": float(nu_v)}

    log = pc.ErrorLog(e0, quad, every=cfg["every"], extra=current)
    t_wall = pc.train(model, log, cfg["adam"], cfg["lbfgs"], external_vars=[log_e, nu_v],
                      display_every=cfg["every"])
    out = current()
    out.update(noise=noise, E_true_GPa=E / 1000, nu_true=NU,
               E_err_pct=100 * (out["E_GPa"] * 1000 - E) / E, nu_err_pct=100 * (out["nu"] - NU) / NU,
               E_init_GPa=E_INIT / 1000, nu_init=NU_INIT, n_points=len(pts),
               t_train_s=t_wall - log.t_excl, iterations_done=int(model.train_state.iteration),
               adam_iters=cfg["adam"], lbfgs_iters_requested=cfg["lbfgs"], quick=quick)
    out.update({f"field_{k}": v for k, v in pc.evaluate(model, e0, quad).items()})
    print(json.dumps(out, indent=2))
    tag = f"n{noise:g}"
    with open(res / f"inverse_pinn_{tag}.json", "w") as f:
        json.dump(out, f, indent=2)
    with open(res / f"inverse_pinn_{tag}_history.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(log.rows[0].keys()))
        wr.writeheader()
        wr.writerows(log.rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--noise", type=float, nargs="+", default=list(NOISE_LEVELS))
    ap.add_argument("--quick", action="store_true", help="few iterations (smoke run, minutes)")
    ap.add_argument("--adam", type=int, default=None)
    ap.add_argument("--lbfgs", type=int, default=None)
    args = ap.parse_args()
    guard_quick_run(args.quick)
    cfg = dict(QUICK if args.quick else FULL)
    if args.adam is not None:
        cfg["adam"] = args.adam
    if args.lbfgs is not None:
        cfg["lbfgs"] = args.lbfgs
    res = results_dir()
    quad = pc.load_quadrature(require(res / "ref_quadrature.npz", "python scripts/02_fea_convergence.py"))
    for noise in args.noise:
        run(noise, cfg, quad, res, args.quick)


if __name__ == "__main__":
    main()
