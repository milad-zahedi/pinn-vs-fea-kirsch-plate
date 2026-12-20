"""Step 3: PINN forward solve (DeepXDE + PyTorch, CPU).

Training: Adam (lr 1e-3, 2000 iterations) then L-BFGS (at most 15000 iterations).
Errors are logged during training with the quadrature of the finest FEA mesh, so the
error-vs-time curve is directly comparable with the FEA convergence series.
Needs results/ref_quadrature.npz (scripts/02_fea_convergence.py).

Usage: python scripts/03_pinn_forward.py [--quick] [--adam N] [--lbfgs N]
Outputs: results/pinn_forward.json, pinn_forward_history.csv, pinn_forward_line.csv,
         pinn_forward_field.npz (final field on a grid), pinn_forward_model-<it>.pt (weights)
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from kirsch import pinn as pc  # noqa: E402
from kirsch.paths import guard_quick_run, require, results_dir  # noqa: E402
from kirsch.problem import L, S, line_above_hole  # noqa: E402

FULL = dict(adam=2000, lbfgs=15000, every=500)
QUICK = dict(adam=200, lbfgs=100, every=50)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    t_setup0 = time.perf_counter()
    model, e0, _ = pc.build()
    log = pc.ErrorLog(e0, quad, every=cfg["every"])
    t_setup = time.perf_counter() - t_setup0

    t_wall = pc.train(model, log, cfg["adam"], cfg["lbfgs"], display_every=cfg["every"])
    t_train = t_wall - log.t_excl

    final = pc.evaluate(model, e0, quad)
    final.update(adam_iters=cfg["adam"], lbfgs_iters_requested=cfg["lbfgs"],
                 iterations_done=int(model.train_state.iteration),
                 t_setup_s=t_setup, t_train_s=t_train,
                 n_params=sum(p.numel() for p in model.net.parameters()),
                 n_collocation=int(model.data.train_x_all.shape[0]), quick=args.quick)
    print(json.dumps(final, indent=2))
    with open(res / "pinn_forward.json", "w") as f:
        json.dump(final, f, indent=2)
    with open(res / "pinn_forward_history.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(log.rows[0].keys()))
        wr.writeheader()
        wr.writerows(log.rows)
    lx, ly = line_above_hole()
    p = model.predict(np.c_[lx, ly] / L)
    np.savetxt(res / "pinn_forward_line.csv", np.c_[ly, p[:, 2] * S], delimiter=",",
               header="y_mm,sxx_pinn_MPa", comments="")
    pc.save_grid_field(model, res / "pinn_forward_field.npz")
    model.save(str(res / "pinn_forward_model"))


if __name__ == "__main__":
    main()
