"""FEA: gmsh mesh + scikit-fem plane-stress solver for the quarter plate with a hole."""
from __future__ import annotations

import os
import tempfile
import time
from typing import Callable

import gmsh
import numpy as np
import skfem
from skfem import (Basis, BilinearForm, ElementTriP1, ElementTriP2, ElementVector, FacetBasis,
                   LinearForm, asm, condense, solve)
from skfem.helpers import ddot, eye, sym_grad, trace

from .exact import kirsch_stress
from .problem import A, E, L, NU, S


def make_mesh(h_hole: float, order: int = 2) -> skfem.Mesh:
    """Quarter plate with hole, graded mesh: size h_hole at the hole, growing to 6 * h_hole
    (capped at L / 4) at distance 2.5 a. order=2 gives curved 6-node triangles,
    order=1 straight-sided triangles (needed when the solution is probed at arbitrary points)."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("plate")
    occ = gmsh.model.occ
    rect = occ.addRectangle(0, 0, 0, L, L)
    disk = occ.addDisk(0, 0, 0, A, A)
    occ.cut([(2, rect)], [(2, disk)])
    occ.synchronize()
    hole_curves = [c for (_, c) in gmsh.model.getEntities(1) if _is_hole_arc(c)]
    assert len(hole_curves) == 1, hole_curves
    f = gmsh.model.mesh.field
    dist = f.add("Distance")
    f.setNumbers(dist, "CurvesList", hole_curves)
    f.setNumber(dist, "Sampling", 200)
    thr = f.add("Threshold")
    f.setNumber(thr, "InField", dist)
    f.setNumber(thr, "SizeMin", h_hole)
    f.setNumber(thr, "SizeMax", min(6 * h_hole, L / 4))
    f.setNumber(thr, "DistMin", 0.0)
    f.setNumber(thr, "DistMax", 2.5 * A)
    f.setAsBackgroundMesh(thr)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)
    if order == 2:
        gmsh.model.mesh.setOrder(2)
    fd, path = tempfile.mkstemp(suffix=".msh")
    os.close(fd)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.write(path)
    gmsh.finalize()
    mesh = skfem.Mesh.load(path)
    os.remove(path)
    return mesh


def _is_hole_arc(c: int) -> bool:
    """The hole arc is the only curve whose bounding box is [0, a] x [0, a]."""
    xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(1, c)
    return abs(xmax - A) < 1e-6 * A and abs(ymax - A) < 1e-6 * A and xmin < 1e-9 and ymin < 1e-9


def solve_fea(mesh: skfem.Mesh, p: int = 2, e: float = E, nu: float = NU,
              load: Callable[[np.ndarray], np.ndarray] | None = None) -> dict:
    """Plane-stress linear elasticity with P1 (p=1) or P2 (p=2) triangles.

    load=None : exact Kirsch tractions on x = L and y = L (case 1).
    load=p(y) : normal traction sigma_xx = p(y) on x = L, no shear; top edge y = L free (case 2).
    Returns a dict with the basis, the displacement vector u, Lame constants and the
    wall time of assembly + solve.
    """
    t0 = time.perf_counter()
    el = ElementTriP2() if p == 2 else ElementTriP1()
    basis = Basis(mesh, ElementVector(el), intorder=2 * p + 2)
    mu = e / (2 * (1 + nu))
    lam = e * nu / (1 - nu ** 2)  # plane-stress lambda*

    @BilinearForm
    def stiff(u, v, w):
        eu = sym_grad(u)
        return ddot(2 * mu * eu + lam * eye(trace(eu), 2), sym_grad(v))

    @LinearForm
    def trac(v, w):
        if load is not None:
            return load(w.x[1]) * v.value[0]
        sxx, syy, sxy = kirsch_stress(w.x[0], w.x[1])
        tx = sxx * w.n[0] + sxy * w.n[1]
        ty = sxy * w.n[0] + syy * w.n[1]
        return tx * v.value[0] + ty * v.value[1]

    K = asm(stiff, basis)
    if load is None:
        outer = mesh.facets_satisfying(lambda x: np.isclose(x[0], L) | np.isclose(x[1], L))
    else:
        outer = mesh.facets_satisfying(lambda x: np.isclose(x[0], L))
    fb = FacetBasis(mesh, ElementVector(el), facets=outer, intorder=2 * p + 4)
    F = asm(trac, fb)
    dx0 = basis.get_dofs(lambda x: np.isclose(x[0], 0.0)).all("u^1")
    dy0 = basis.get_dofs(lambda x: np.isclose(x[1], 0.0)).all("u^2")
    D = np.unique(np.r_[dx0, dy0])
    u = solve(*condense(K, F, D=D))
    t_solve = time.perf_counter() - t0
    return {"basis": basis, "u": u, "mu": mu, "lam": lam, "p": p, "el": el,
            "t_solve": t_solve, "ndof": basis.N}


def stresses_qp(sol: dict) -> dict:
    """Displacements and stresses at the quadrature points (n_elements x n_qp),
    with coordinates x, y and weights w (quadrature weight * |J|)."""
    basis, u = sol["basis"], sol["u"]
    w = basis.interpolate(u)
    g = w.grad  # (2, 2, ne, nq)
    exx, eyy, exy = g[0, 0], g[1, 1], 0.5 * (g[0, 1] + g[1, 0])
    mu, lam = sol["mu"], sol["lam"]
    tr = exx + eyy
    sxx = 2 * mu * exx + lam * tr
    syy = 2 * mu * eyy + lam * tr
    sxy = 2 * mu * exy
    X = basis.global_coordinates().value  # (2, ne, nq)
    return {"ux": w.value[0], "uy": w.value[1], "sxx": sxx, "syy": syy, "sxy": sxy,
            "x": X[0], "y": X[1], "w": basis.dx}


def nodal_stress(sol: dict):
    """L2 projection of the stresses onto a continuous scalar space of the same order.
    Returns (scalar basis, dict of nodal arrays sxx, syy, sxy)."""
    sb = sol["basis"].with_element(sol["el"])
    q = stresses_qp(sol)
    return sb, {k: sb.project(q[k]) for k in ("sxx", "syy", "sxy")}


def kt_and_line(sol: dict) -> tuple[float, np.ndarray, np.ndarray]:
    """Kt = projected nodal sxx at (0, a) / S, and nodal sxx along x = 0, a <= y <= L."""
    sb, ns = nodal_stress(sol)
    X = sb.doflocs
    i0 = np.argmin((X[0] - 0.0) ** 2 + (X[1] - A) ** 2)
    assert np.hypot(X[0, i0], X[1, i0] - A) < 1e-8 * A
    on = np.where(np.abs(X[0]) < 1e-9 * L)[0]
    on = on[np.argsort(X[1, on])]
    return float(ns["sxx"][i0] / S), X[1, on], ns["sxx"][on]


def probe_stress(sol: dict, pts: np.ndarray):
    """Projected nodal stresses probed at arbitrary points pts (n, 2).
    Needs a straight-sided mesh (make_mesh(..., order=1))."""
    sb, ns = nodal_stress(sol)
    P = sb.probes(pts.T)
    return P @ ns["sxx"], P @ ns["syy"], P @ ns["sxy"]
