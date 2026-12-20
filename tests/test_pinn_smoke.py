"""PINN smoke tests: the models build, train a few iterations and respect the hard BCs."""
import numpy as np
import pytest

pc = pytest.importorskip("kirsch.pinn")

from kirsch import case2_pinn  # noqa: E402
from kirsch.case2 import sensor_points  # noqa: E402
from kirsch.inverse_data import E0_SCALE, E_INIT, NU_INIT, measurements  # noqa: E402


class _NoLog(pc.dde.callbacks.Callback):
    pass


def test_forward_trains_and_symmetry_is_hard():
    model, e0, _ = pc.build()
    pc.train(model, _NoLog(), adam_iters=3, lbfgs_iters=2, display_every=1000)
    assert model.train_state.iteration >= 3
    pts = np.array([[0.0, 0.5], [0.0, 0.9], [0.5, 0.0], [0.9, 0.0]])
    out = model.predict(pts)
    assert np.allclose(out[:2, 0], 0.0) and np.allclose(out[2:, 1], 0.0)   # ux(0, y) = 0, uy(x, 0) = 0
    assert np.allclose(out[:, 4], 0.0)                                      # sxy = 0 on both lines
    assert np.all(np.isfinite(out))


def test_forward_evaluate_runs():
    model, e0, _ = pc.build()
    pc.train(model, _NoLog(), adam_iters=2, lbfgs_iters=0, display_every=1000)
    rng = np.random.default_rng(0)
    x = rng.uniform(15, 45, 50)
    y = rng.uniform(15, 45, 50)
    res = pc.evaluate(model, e0, (x, y, np.full(50, 1.0)))
    assert set(res) == {"Kt", "Kt_err_pct", "relL2_u", "relL2_sigma"}


def test_inverse_variables_are_trained():
    pts, ux, uy = measurements(0.0)
    model, e0, (log_e, nu_v) = pc.build(inverse=dict(points=pts, ux=ux, uy=uy, e0=E0_SCALE,
                                                     e_init=E_INIT, nu_init=NU_INIT))
    before = (float(log_e), float(nu_v))
    pc.train(model, _NoLog(), adam_iters=3, lbfgs_iters=0, external_vars=[log_e, nu_v], display_every=1000)
    assert (float(log_e), float(nu_v)) != before


@pytest.mark.parametrize("mode", case2_pinn.MODES)
def test_case2_models_train(mode):
    sp = sensor_points()
    meas = np.tile([[100.0, 10.0, 5.0]], (len(sp), 1))
    model = case2_pinn.build(mode, sp, meas)
    pc.train(model, _NoLog(), adam_iters=3, lbfgs_iters=0, display_every=1000)
    assert np.all(np.isfinite(model.predict(sp / 50.0)))
