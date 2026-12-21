"""Step 6: sigma_xx field maps for the forward problem: exact | FEA | PINN, the FEA mesh,
and the absolute error of FEA and PINN against the exact solution.

FEA: T6, h_hole = a/8 (projected nodal stresses). PINN: final network output on a regular
121 x 121 grid (results/pinn_forward_field.npz, written by scripts/03_pinn_forward.py).
Output: figures/2_forward/forward_field_maps.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from kirsch.exact import kirsch_stress  # noqa: E402
from kirsch.fea import make_mesh, nodal_stress, solve_fea  # noqa: E402
from kirsch.paths import figures_dir, require, results_dir  # noqa: E402
from kirsch.plotting import plt, set_style  # noqa: E402
from kirsch.problem import A, L, S  # noqa: E402

VMIN, VMAX, EMAX = -110.0, 310.0, 8.0


def corner_triangulation(mesh) -> mtri.Triangulation:
    """Linear triangulation from the corner vertices of a (possibly quadratic) mesh."""
    return mtri.Triangulation(mesh.p[0], mesh.p[1], mesh.t[:3].T)


def main() -> None:
    res, figs = results_dir(), figures_dir()
    set_style()
    plt.rcParams["axes.grid"] = False

    mesh = make_mesh(A / 8, order=2)
    sol = solve_fea(mesh, p=2)
    _, ns = nodal_stress(sol)
    nv = mesh.p.shape[1]
    tri_fea = corner_triangulation(mesh)
    s_fea = ns["sxx"][:nv]                       # P2: vertex dofs come first
    err_fea = np.abs(s_fea - kirsch_stress(mesh.p[0], mesh.p[1])[0])

    fine = make_mesh(A / 32, order=1)
    tri_f = corner_triangulation(fine)
    s_ex = kirsch_stress(fine.p[0], fine.p[1])[0]

    d = np.load(require(res / "pinn_forward_field.npz", "python scripts/03_pinn_forward.py"))
    n = int(round(np.sqrt(d["grid"].shape[0])))
    X = d["grid"][:, 0].astype(float).reshape(n, n) * L
    Y = d["grid"][:, 1].astype(float).reshape(n, n) * L
    hole = np.hypot(X, Y) < A
    s_pinn = np.ma.array(d["out"][:, 2].astype(float).reshape(n, n) * S, mask=hole)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_ex_grid = kirsch_stress(X, Y)[0]
    err_pinn = np.ma.array(np.abs(s_pinn - s_ex_grid), mask=hole)

    norm = TwoSlopeNorm(vmin=VMIN, vcenter=0, vmax=VMAX)
    levels = np.linspace(VMIN, VMAX, 43)
    elev = np.linspace(0, EMAX, 31)
    fig, axs = plt.subplots(2, 3, figsize=(12, 8.2))
    cf = axs[0, 0].tricontourf(tri_f, np.clip(s_ex, VMIN, VMAX), levels=levels, cmap="RdBu_r", norm=norm)
    axs[0, 0].set_title("Exact (Kirsch)", loc="left")
    axs[0, 1].tricontourf(tri_fea, np.clip(s_fea, VMIN, VMAX), levels=levels, cmap="RdBu_r", norm=norm)
    axs[0, 1].set_title(f"FEA T6, {mesh.nelements} elements", loc="left")
    axs[0, 2].contourf(X, Y, np.clip(s_pinn, VMIN, VMAX), levels=levels, cmap="RdBu_r", norm=norm)
    axs[0, 2].set_title("PINN", loc="left")
    for ax, s in zip(axs[0], (s_ex, s_fea, s_pinn)):
        ax.text(L * 0.97, L * 0.95, f"max {float(np.max(s)):.0f} MPa", ha="right", va="top",
                bbox=dict(fc="white", ec="none", alpha=0.8))
    fig.colorbar(cf, ax=axs[0].tolist(), shrink=0.9, pad=0.02).set_label(r"$\sigma_{xx}$ [MPa]")

    axs[1, 0].triplot(tri_fea, color="tab:blue", lw=0.4)
    axs[1, 0].set_title("FEA mesh", loc="left")
    ce = axs[1, 1].tricontourf(tri_fea, np.clip(err_fea, 0, EMAX), levels=elev, cmap="Oranges")
    axs[1, 1].set_title(f"FEA |error|, max {err_fea.max():.1f} MPa", loc="left")
    axs[1, 2].contourf(X, Y, np.clip(err_pinn, 0, EMAX), levels=elev, cmap="Oranges")
    axs[1, 2].set_title(f"PINN |error|, max {float(err_pinn.max()):.1f} MPa", loc="left")
    cb = fig.colorbar(ce, ax=axs[1].tolist(), shrink=0.9, pad=0.02)
    cb.set_ticks(np.arange(0, EMAX + 0.1, 2))
    cb.set_label(r"|$\sigma_{xx}$ - exact| [MPa] (clipped at 8)")

    t = np.linspace(0, np.pi / 2, 100)
    for i, ax in enumerate(axs.ravel()):
        ax.plot(A * np.cos(t), A * np.sin(t), color="black", lw=1)
        ax.set_aspect("equal")
        ax.set_xlim(0, L)
        ax.set_ylim(0, L)
        ax.set_xlabel("x [mm]")
        if i % 3 == 0:
            ax.set_ylabel("y [mm]")
    fig.suptitle(r"Quarter plate with a hole, $\sigma_{xx}$ under S = 100 MPa along x",
                 x=0.02, y=0.96, ha="left", fontsize=13)
    fig.savefig(figures_dir("2_forward") / "forward_field_maps.png", bbox_inches="tight")
    plt.close(fig)
    print(f"max |error|: FEA {err_fea.max():.2f} MPa, PINN {float(err_pinn.max()):.2f} MPa")


if __name__ == "__main__":
    main()
