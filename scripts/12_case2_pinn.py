"""Case 2, step 3: networks trained on the 12 rosettes, with NO load information on x = L.

  --mode pinn : physics (equilibrium + Hooke) + free hole + free top edge + hard symmetry
                + rosette data. Adam (2000 it) then L-BFGS (at most 15000 it).
  --mode data : same network, rosette data only (no physics, no boundary conditions).
                Adam (5000 it).
Needs results/case2/reference*.{json,npz} (scripts/10_case2_reference.py).

Usage: python scripts/12_case2_pinn.py --mode pinn|data [--quick]
Outputs: results/case2/<mode>.json, <mode>_history.csv, <mode>_field.npz (final grid field),
         <mode>_model-<it>.pt (weights)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from kirsch import case2_pinn  # noqa: E402
from kirsch import pinn as pc  # noqa: E402
from kirsch.case2 import plot_grid  # noqa: E402
from kirsch.paths import guard_quick_run, require, results_dir  # noqa: E402
from kirsch.problem import L, S  # noqa: E402

FULL = {"pinn": dict(adam=2000, lbfgs=15000, every=250), "data": dict(adam=5000, lbfgs=0, every=250)}
QUICK = {"pinn": dict(adam=200, lbfgs=100, every=50), "data": dict(adam=300, lbfgs=0, every=50)}
LBFGS_ITER_PER_STEP = 250   # L-BFGS steps of 250 iterations (log resolution)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=case2_pinn.MODES, default="pinn")
    ap.add_argument("--quick", action="store_true", help="few iterations (smoke run, minutes)")
    ap.add_argument("--adam", type=int, default=None)
    ap.add_argument("--lbfgs", type=int, default=None)
    args = ap.parse_args()
    guard_quick_run(args.quick)
    cfg = dict((QUICK if args.quick else FULL)[args.mode])
    if args.adam is not None:
        cfg["adam"] = args.adam
    if args.lbfgs is not None:
        cfg["lbfgs"] = args.lbfgs

    out = results_dir("case2")
    how = "python scripts/10_case2_reference.py"
    ref = np.load(require(out / "reference_grid.npz", how))
    qz = np.load(require(out / "reference_quadrature.npz", how))
    q = {k: qz[k] for k in ("x", "y", "w", "sxx", "syy", "sxy")}
    peak_ref = json.load(open(require(out / "reference.json", how)))["peak_ref_MPa"]

    model = case2_pinn.build(args.mode, ref["sensors"], ref["sens_meas"])
    log = case2_pinn.PeakLog(q, peak_ref, every=cfg["every"])
    pc.train(model, log, cfg["adam"], cfg["lbfgs"], display_every=1000,
             lbfgs_iter_per_step=LBFGS_ITER_PER_STEP)

    final = dict(log.rows[-1])
    final.update(mode=args.mode, peak_ref_MPa=peak_ref, n_sensors=len(ref["sensors"]),
                 adam_iters=cfg["adam"], lbfgs_iters_requested=cfg["lbfgs"], quick=args.quick)
    with open(out / f"{args.mode}.json", "w") as f:
        json.dump(final, f, indent=2)
    with open(out / f"{args.mode}_history.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(log.rows[0].keys()))
        wr.writeheader()
        wr.writerows(log.rows)
    _, _, gpts, ginside = plot_grid()
    s = (model.predict(gpts / L)[:, 2:5] * S).astype(np.float32)
    np.savez_compressed(out / f"{args.mode}_field.npz", s=s, inside=ginside)
    model.save(str(out / f"{args.mode}_model"))
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
