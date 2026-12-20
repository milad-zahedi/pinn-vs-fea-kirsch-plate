"""Inverse-problem measurements and the case-2 load, sensors and grid."""
import numpy as np

from kirsch.case2 import mean_load, p_true, plot_grid, sensor_points
from kirsch.exact import kirsch_disp
from kirsch.inverse_data import N_POINTS, measurements
from kirsch.problem import A, L, S


def test_measurements_noise_free_are_exact():
    pts, ux, uy = measurements(0.0)
    assert pts.shape == (N_POINTS, 2)
    assert np.all(np.hypot(pts[:, 0], pts[:, 1]) >= 1.2 * A)
    ex, ey = kirsch_disp(pts[:, 0], pts[:, 1])
    assert np.allclose(ux, ex) and np.allclose(uy, ey)


def test_measurements_noise_level_and_determinism():
    p0, ux0, uy0 = measurements(0.0)
    p1, ux1, uy1 = measurements(0.05)
    p2, ux2, _ = measurements(0.05)
    assert np.array_equal(p0, p1) and np.array_equal(ux1, ux2)
    rms = np.sqrt(np.mean(np.r_[ux0, uy0] ** 2))
    dev = np.std(np.r_[ux1 - ux0, uy1 - uy0])
    assert 0.02 * rms < dev < 0.1 * rms


def test_case2_load():
    assert np.isclose(p_true(0.0), 2.0 * S)
    assert np.isclose(p_true(L), S * (0.4 + 1.6 * np.exp(-16.0)))
    y = np.linspace(0, L, 50)
    assert np.all(np.diff(p_true(y)) < 0)
    assert np.isclose(mean_load(), 75.44907647157976, rtol=1e-9)


def test_case2_sensors_and_grid():
    sp = sensor_points()
    assert sp.shape == (12, 2)
    assert np.all(np.hypot(sp[:, 0], sp[:, 1]) >= 2 * A)
    X, Y, pts, inside = plot_grid()
    assert pts.shape == (121 * 121, 2) and X.shape == (121, 121)
    assert not np.any(inside & (np.hypot(pts[:, 0], pts[:, 1]) < A))
