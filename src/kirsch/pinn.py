"""Physics-informed neural network (DeepXDE, PyTorch backend, CPU) for the Kirsch benchmark.

Mixed displacement-stress formulation: the network maps (X, Y) to
(ux, uy, sxx, syy, sxy) in non-dimensional form
    X = x / L,   sigma_hat = sigma / S,   u_hat = u * E0 / (S * L).
Loss = equilibrium (2 residuals) + plane-stress Hooke's law (3 residuals) in the domain
     + traction BCs on the hole (free) and on the right and top edges (exact Kirsch).
Symmetry BCs are built into the network output (hard constraints):
    ux = X * N0,   uy = Y * N1,   sxy = X * Y * N4.
Inverse problem: e = E / E0 (trained as log e) and nu are trainable variables, and the
measured displacements are added as extra loss terms.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("DDE_BACKEND", "pytorch")

import deepxde as dde  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .exact import kirsch_stress  # noqa: E402
from .metrics import field_errors  # noqa: E402
from .problem import A, E, KT_EXACT, L, NU, S  # noqa: E402

RHO = A / L  # hole radius in non-dimensional units

# Network and collocation sizes used for all published runs.
NET_WIDTH, NET_DEPTH = 50, 4
NUM_DOMAIN, NUM_BOUNDARY = 3000, 800


def make_geom():
    return dde.geometry.Rectangle([0, 0], [1, 1]) - dde.geometry.Disk([0, 0], RHO)


def hole_anchors(n_ring: int = 1500, n_arc: int = 300, seed: int = 0) -> np.ndarray:
    """Extra collocation points near the hole, where the stress gradient is high."""
    rng = np.random.default_rng(seed)
    r = RHO * (1 + rng.uniform(0, 1, n_ring) ** 2 * 1.5)
    t = rng.uniform(0, np.pi / 2, n_ring)
    ring = np.c_[r * np.cos(t), r * np.sin(t)]
    t2 = np.linspace(0, np.pi / 2, n_arc)
    arc = np.c_[RHO * np.cos(t2), RHO * np.sin(t2)]
    return np.r_[ring, arc]


def output_transform(x, out):
    """Hard symmetry constraints: ux = 0 and sxy = 0 on X = 0; uy = 0 and sxy = 0 on Y = 0."""
    X, Y = x[:, 0:1], x[:, 1:2]
    return torch.cat([X * out[:, 0:1], Y * out[:, 1:2], out[:, 2:3], out[:, 3:4],
                      X * Y * out[:, 4:5]], dim=1)


def make_pde(e, nu):
    """PDE residuals. e (= E / E0) and nu are floats (forward) or torch tensors (inverse)."""
    def pde(x, y):
        def J(i, j):
            return dde.grad.jacobian(y, x, i=i, j=j)
        sxx, syy, sxy = y[:, 2:3], y[:, 3:4], y[:, 4:5]
        exx, eyy = J(0, 0), J(1, 1)
        gxy = J(0, 1) + J(1, 0)
        c = e / (1 - nu ** 2)
        return [J(2, 0) + J(4, 1),
                J(4, 0) + J(3, 1),
                sxx - c * (exx + nu * eyy),
                syy - c * (eyy + nu * exx),
                sxy - e / (2 * (1 + nu)) * gxy]
    return pde


def _make_pde_inverse(log_e, nu_v):
    def pde(x, y):
        return make_pde(torch.exp(log_e), nu_v)(x, y)
    return pde


def on_hole(x, on_boundary):
    return on_boundary and np.isclose(np.hypot(x[0], x[1]), RHO)


def on_right(x, on_boundary):
    return on_boundary and np.isclose(x[0], 1.0)


def on_top(x, on_boundary):
    return on_boundary and np.isclose(x[1], 1.0)


def hole_traction(k: int):
    """Traction component k (0: tx, 1: ty) on the hole, outward normal of the plate = -r/|r|."""
    def f(x, y, _):
        r = torch.sqrt(x[:, 0:1] ** 2 + x[:, 1:2] ** 2)
        nx, ny = -x[:, 0:1] / r, -x[:, 1:2] / r
        if k == 0:
            return y[:, 2:3] * nx + y[:, 4:5] * ny
        return y[:, 4:5] * nx + y[:, 3:4] * ny
    return f


def _exact_hat(x):
    sxx, syy, sxy = kirsch_stress(x[:, 0:1] * L, x[:, 1:2] * L, xp=torch)
    return sxx / S, syy / S, sxy / S


def make_bcs(geom) -> list:
    """Free hole; exact Kirsch tractions on the right (sxx, sxy) and top (syy, sxy) edges."""
    return [dde.icbc.OperatorBC(geom, hole_traction(0), on_hole),
            dde.icbc.OperatorBC(geom, hole_traction(1), on_hole),
            dde.icbc.OperatorBC(geom, lambda x, y, _: y[:, 2:3] - _exact_hat(x)[0], on_right),
            dde.icbc.OperatorBC(geom, lambda x, y, _: y[:, 4:5] - _exact_hat(x)[2], on_right),
            dde.icbc.OperatorBC(geom, lambda x, y, _: y[:, 3:4] - _exact_hat(x)[1], on_top),
            dde.icbc.OperatorBC(geom, lambda x, y, _: y[:, 4:5] - _exact_hat(x)[2], on_top)]


def make_net():
    net = dde.nn.FNN([2] + [NET_WIDTH] * NET_DEPTH + [5], "tanh", "Glorot normal")
    net.apply_output_transform(output_transform)
    return net


def configure(seed: int = 0) -> None:
    """Seed, float32, and one CPU thread (fastest on the 2-core test CPU, measured)."""
    dde.config.set_random_seed(seed)
    dde.config.set_default_float("float32")
    torch.set_num_threads(1)


def build(seed: int = 0, inverse: dict | None = None):
    """Build the case-1 model.

    inverse: None for the forward problem, or dict(points=(n, 2) [mm], ux=(n,), uy=(n,),
             e0, e_init, nu_init) for the inverse problem.
    Returns (model, e0, external trainable variables).
    """
    configure(seed)
    geom = make_geom()
    bcs = make_bcs(geom)
    ext_vars: list = []
    if inverse is None:
        e0 = E
        pde = make_pde(1.0, NU)
    else:
        e0 = inverse["e0"]
        log_e = dde.Variable(float(np.log(inverse["e_init"] / e0)))
        nu_v = dde.Variable(float(inverse["nu_init"]))
        ext_vars = [log_e, nu_v]
        pts = inverse["points"] / L
        us = S * L / e0
        bcs += [dde.icbc.PointSetBC(pts, (inverse["ux"] / us)[:, None], component=0),
                dde.icbc.PointSetBC(pts, (inverse["uy"] / us)[:, None], component=1)]
        pde = _make_pde_inverse(log_e, nu_v)
    anchors = hole_anchors(seed=seed)
    if inverse is not None:
        anchors = np.r_[anchors, inverse["points"] / L]
    data = dde.data.PDE(geom, pde, bcs, num_domain=NUM_DOMAIN, num_boundary=NUM_BOUNDARY,
                        anchors=anchors, train_distribution="pseudo", num_test=1000)
    model = dde.Model(data, make_net())
    return model, e0, ext_vars


def load_quadrature(path: Path):
    """Quadrature points/weights of the finest T6 mesh (written by scripts/02_fea_convergence.py)."""
    q = np.load(path)
    return q["x"], q["y"], q["w"]


def evaluate(model, e0: float, quad) -> dict:
    """Kt and relative L2 errors of displacement and stress (quadrature of the finest FEA mesh)."""
    xq, yq, wq = quad
    p = model.predict(np.c_[xq / L, yq / L])
    us = S * L / e0
    eu, es = field_errors(xq, yq, wq, p[:, 0] * us, p[:, 1] * us, p[:, 2] * S, p[:, 3] * S, p[:, 4] * S)
    kt = float(model.predict(np.array([[0.0, RHO]]))[0, 2])
    return {"Kt": kt, "Kt_err_pct": 100 * (kt - KT_EXACT) / KT_EXACT, "relL2_u": eu, "relL2_sigma": es}


class ErrorLog(dde.callbacks.Callback):
    """Every `every` iterations: Kt, relative L2 errors and the training wall time
    (time spent in this logging is excluded)."""

    def __init__(self, e0: float, quad, every: int = 500, extra=None):
        super().__init__()
        self.e0, self.quad, self.every, self.extra = e0, quad, every, extra
        self.rows: list[dict] = []
        self.t_start, self.t_excl, self.last = None, 0.0, -1

    def on_train_begin(self):
        if self.t_start is None:
            self.t_start = time.perf_counter()

    def on_epoch_end(self):
        it = self.model.train_state.iteration
        if it - self.last < self.every and it % self.every:
            return
        self.last = it
        t0 = time.perf_counter()
        row = evaluate(self.model, self.e0, self.quad)
        row.update(iteration=it, t_train_s=t0 - self.t_start - self.t_excl,
                   loss=float(np.sum(self.model.train_state.loss_train)))
        if self.extra:
            row.update(self.extra())
        self.rows.append(row)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        self.t_excl += time.perf_counter() - t0


def train(model, log, adam_iters: int, lbfgs_iters: int, external_vars=None,
          display_every: int = 500, lbfgs_iter_per_step: int | None = None) -> float:
    """Adam (lr 1e-3) then L-BFGS. Returns the wall time of training."""
    ext = external_vars or None
    model.compile("adam", lr=1e-3, external_trainable_variables=ext)
    t0 = time.perf_counter()
    model.train(iterations=adam_iters, callbacks=[log], display_every=display_every)
    if lbfgs_iters > 0:
        dde.optimizers.set_LBFGS_options(maxiter=lbfgs_iters)
        opts = dde.optimizers.config.LBFGS_options
        if lbfgs_iter_per_step is not None:
            opts["iter_per_step"] = lbfgs_iter_per_step
        if lbfgs_iters < opts["iter_per_step"]:
            # Short runs only (quick mode, tests): DeepXDE runs L-BFGS in steps of
            # iter_per_step iterations, so a step must not be longer than the whole run.
            opts["fun_per_step"] = max(1, opts["fun_per_step"] * lbfgs_iters // opts["iter_per_step"])
            opts["iter_per_step"] = lbfgs_iters
        model.compile("L-BFGS", external_trainable_variables=ext)
        model.train(callbacks=[log], display_every=display_every)
    return time.perf_counter() - t0


def grid_points(n: int = 121) -> np.ndarray:
    """Regular n x n grid on the non-dimensional square [0, 1]^2 (points inside the hole included)."""
    g = np.linspace(0, 1, n)
    GX, GY = np.meshgrid(g, g)
    return np.c_[GX.ravel(), GY.ravel()]


def save_grid_field(model, path: Path, n: int = 121) -> None:
    """Final network output on a regular grid: grid (N, 2, non-dim), out (N, 5: ux, uy, sxx,
    syy, sxy, non-dim). Used for the field figures."""
    grid = grid_points(n)
    np.savez_compressed(path, grid=grid.astype(np.float32), out=model.predict(grid).astype(np.float32))
