"""FEA: convergence on coarse meshes and exact reproduction of the committed results."""
import csv
from pathlib import Path

import numpy as np
import pytest

from kirsch.fea import kt_and_line, make_mesh, solve_fea, stresses_qp
from kirsch.metrics import field_errors
from kirsch.problem import A

RESULTS = Path(__file__).resolve().parents[1] / "results"


def run(k: int, p: int):
    sol = solve_fea(make_mesh(A / k, order=p), p=p)
    q = stresses_qp(sol)
    eu, es = field_errors(q["x"], q["y"], q["w"], q["ux"], q["uy"], q["sxx"], q["syy"], q["sxy"])
    kt, _, _ = kt_and_line(sol)
    return kt, eu, es, sol


@pytest.mark.parametrize("p", [1, 2])
def test_error_decreases_with_refinement(p):
    kt2, eu2, es2, _ = run(2, p)
    kt4, eu4, es4, _ = run(4, p)
    assert es4 < es2 and eu4 < eu2
    assert abs(kt4 - 3.0) < abs(kt2 - 3.0)


def test_quadratic_better_than_linear():
    _, _, es_t3, _ = run(4, 1)
    _, _, es_t6, _ = run(4, 2)
    assert es_t6 < 0.5 * es_t3


def test_matches_committed_convergence_table():
    """Meshing and solving are deterministic: the committed T6, h = a/4 row is reproduced."""
    rows = list(csv.DictReader(open(RESULTS / "fea_convergence.csv")))
    row = next(r for r in rows if r["element"].startswith("T6") and np.isclose(float(r["h_hole_mm"]), A / 4))
    kt, eu, es, sol = run(4, 2)
    assert sol["ndof"] == int(row["n_dof"])
    assert np.isclose(kt, float(row["Kt"]), rtol=1e-9)
    assert np.isclose(eu, float(row["relL2_u"]), rtol=1e-6)
    assert np.isclose(es, float(row["relL2_sigma"]), rtol=1e-6)
