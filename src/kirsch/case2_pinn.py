"""Case 2 networks: PINN with rosette data and no load information, and a data-only network.

mode = "pinn": equilibrium + Hooke residuals, free hole, free top edge, hard symmetry,
               and the 12 rosette stresses. Nothing is imposed on the loaded edge x = L.
mode = "data": same network, rosette data only (no physics, no boundary conditions).
"""
from __future__ import annotations

import time

import deepxde as dde
import numpy as np

from . import pinn as pc
from .metrics import rel_l2_sigma_vs
from .problem import L, NU, S

MODES = ("pinn", "data")


def build(mode: str, sensors_mm: np.ndarray, meas_mpa: np.ndarray, seed: int = 0):
    """Return a DeepXDE model. sensors_mm (12, 2), meas_mpa (12, 3: sxx, syy, sxy)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    pc.configure(seed)
    geom = pc.make_geom()
    sp = sensors_mm / L
    meas = meas_mpa / S
    data_bcs = [dde.icbc.PointSetBC(sp, meas[:, i:i + 1], component=2 + i) for i in range(3)]
    if mode == "pinn":
        bcs = [dde.icbc.OperatorBC(geom, pc.hole_traction(0), pc.on_hole),
               dde.icbc.OperatorBC(geom, pc.hole_traction(1), pc.on_hole),
               dde.icbc.OperatorBC(geom, lambda x, y, _: y[:, 3:4], pc.on_top),
               dde.icbc.OperatorBC(geom, lambda x, y, _: y[:, 4:5], pc.on_top)] + data_bcs
        data = dde.data.PDE(geom, pc.make_pde(1.0, NU), bcs, num_domain=pc.NUM_DOMAIN,
                            num_boundary=pc.NUM_BOUNDARY, anchors=np.r_[pc.hole_anchors(), sp],
                            train_distribution="pseudo", num_test=500)
    else:
        data = dde.data.PDE(geom, lambda x, y: [], data_bcs, num_domain=0, num_boundary=0,
                            anchors=sp, num_test=50)
    return dde.Model(data, pc.make_net())


class PeakLog(dde.callbacks.Callback):
    """Every `every` iterations (and at the end of each training phase): peak stress
    sigma_xx(0, a), its error vs the reference, and the stress-field L2 error vs the
    reference at the quadrature points of the finest reference mesh."""

    def __init__(self, q: dict, peak_ref: float, every: int = 250):
        super().__init__()
        self.q, self.peak_ref, self.every = q, peak_ref, every
        self.Xq = np.c_[q["x"], q["y"]] / L
        self.rows: list[dict] = []
        self.t0, self.excl, self.last = None, 0.0, -1

    def on_train_begin(self):
        if self.t0 is None:
            self.t0 = time.perf_counter()

    def on_epoch_end(self):
        it = self.model.train_state.iteration
        if it - self.last < self.every and it % self.every:
            return
        self._log(it)

    def on_train_end(self):
        it = self.model.train_state.iteration
        if it != self.last:
            self._log(it)

    def _log(self, it: int):
        self.last = it
        t = time.perf_counter()
        p = self.model.predict(self.Xq) * S
        peak = float(self.model.predict(np.array([[0.0, pc.RHO]]))[0, 2] * S)
        row = {"iteration": it, "t_train_s": t - self.t0 - self.excl, "peak_MPa": peak,
               "peak_err_pct": 100 * (peak - self.peak_ref) / self.peak_ref,
               "relL2_sigma": rel_l2_sigma_vs(self.q, p[:, 2], p[:, 3], p[:, 4])}
        self.rows.append(row)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        self.excl += time.perf_counter() - t
