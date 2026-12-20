"""Exact Kirsch solution: equilibrium, Hooke's law, boundary conditions, Kt = 3."""
import numpy as np

from kirsch.exact import kirsch_disp, kirsch_stress, self_checks
from kirsch.problem import A, E, L, NU, S


def test_self_checks():
    c = self_checks()
    assert c["equilibrium_residual_max_MPa_per_mm"] < 1e-5
    assert c["hooke_strain_mismatch_rel"] < 1e-6
    assert c["hole_traction_max_MPa"] < 1e-10
    assert c["ux_on_x0_max_mm"] < 1e-15
    assert c["uy_on_y0_max_mm"] < 1e-15
    assert c["sxy_on_symmetry_max_MPa"] < 1e-10


def test_kt_is_three():
    assert np.isclose(kirsch_stress(0.0, A)[0] / S, 3.0)
    # at (a, 0) the hoop stress is -S
    assert np.isclose(kirsch_stress(A, 0.0)[1], -S)


def test_far_field_tends_to_uniaxial_tension():
    sxx, syy, sxy = kirsch_stress(1e4 * A, 3e4 * A)
    assert np.allclose([sxx, syy, sxy], [S, 0.0, 0.0], atol=1e-4 * S)


def test_hooke_at_a_point():
    x, y, h = 30.0, 20.0, 1e-5
    exx = (kirsch_disp(x + h, y)[0] - kirsch_disp(x - h, y)[0]) / (2 * h)
    sxx, syy, _ = kirsch_stress(x, y)
    assert np.isclose(exx, (sxx - NU * syy) / E, rtol=1e-6)


def test_torch_and_numpy_agree():
    import torch
    x, y = np.array([12.0, 30.0, 49.0]), np.array([5.0, 20.0, 49.0])
    ref = kirsch_stress(x, y)
    got = kirsch_stress(torch.tensor(x), torch.tensor(y), xp=torch)
    for r, g in zip(ref, got):
        assert np.allclose(r, g.numpy())
    assert L > A
