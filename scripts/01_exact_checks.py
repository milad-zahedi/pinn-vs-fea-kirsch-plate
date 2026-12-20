"""Step 1: exact Kirsch solution and its numerical self-checks.

Checks (central finite differences): equilibrium, plane-stress Hooke's law, traction-free
hole, symmetry conditions, Kt = 3.
Outputs: results/exact_checks.json, results/exact_line.csv (sxx along x = 0).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from kirsch.exact import kirsch_stress, self_checks  # noqa: E402
from kirsch.paths import results_dir  # noqa: E402
from kirsch.problem import line_above_hole  # noqa: E402


def main() -> None:
    res = results_dir()
    checks = self_checks()
    print(json.dumps(checks, indent=2))
    with open(res / "exact_checks.json", "w") as f:
        json.dump(checks, f, indent=2)
    lx, ly = line_above_hole()
    np.savetxt(res / "exact_line.csv", np.c_[ly, kirsch_stress(lx, ly)[0]], delimiter=",",
               header="y_mm,sxx_exact_MPa", comments="")


if __name__ == "__main__":
    main()
