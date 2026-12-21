"""Problem sketch: geometry, loads, boundary conditions and measurement points of both cases.

Output: figures/1_problem/problem_setup.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from kirsch.case2 import p_true, sensor_points  # noqa: E402
from kirsch.exact import kirsch_stress  # noqa: E402
from kirsch.inverse_data import measurements  # noqa: E402
from kirsch.paths import figures_dir  # noqa: E402
from kirsch.plotting import PINN, plt, set_style  # noqa: E402
from kirsch.problem import A, L  # noqa: E402

ARROW = 0.1                  # arrow length per MPa [mm] (10 mm per 100 MPa)


def plate(ax) -> None:
    t = np.linspace(0, np.pi / 2, 100)
    xs = np.r_[A, L, L, 0, 0, A * np.cos(t)[::-1][:-1]]
    ys = np.r_[0, 0, L, L, A, A * np.sin(t)[::-1][:-1]]
    ax.fill(xs, ys, color="#eef2f7", ec="black", lw=1.2)
    for x0, y0, x1, y1 in [(0, A, 0, L), (A, 0, L, 0)]:
        ax.plot([x0, x1], [y0, y1], color="black", lw=2.5, ls=(0, (2, 2)))
    ax.text(-2, (A + L) / 2, "symmetry\nux = 0, txy = 0", rotation=90, ha="right", va="center", fontsize=8)
    ax.text((A + L) / 2, -2, "symmetry: uy = 0, txy = 0", ha="center", va="top", fontsize=8)
    ax.text(A * 0.78, A * 0.78, "free hole", ha="left", va="bottom", fontsize=8)
    ax.annotate("", xy=(A / np.sqrt(2), A / np.sqrt(2)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8))
    ax.text(4.2, 2.2, "a", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(-12, L + 32)
    ax.set_ylim(-18, L + 10)
    ax.axis("off")


def main() -> None:
    set_style()
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.4))

    ax = axs[0]
    plate(ax)
    y = np.linspace(1.5, L - 1.5, 9)
    sxx = kirsch_stress(np.full_like(y, L), y)[0]
    for yi, si in zip(y, sxx):
        ax.annotate("", xy=(L + si * ARROW, yi), xytext=(L, yi), arrowprops=dict(arrowstyle="-|>", lw=1))
    ax.text(L / 2, L + 1.5, "exact Kirsch tractions (small)", ha="center", va="bottom", fontsize=8)
    ax.text(L + 16, L - 4, "exact Kirsch\ntractions", ha="center", fontsize=8)
    pts, _, _ = measurements()
    ax.plot(pts[:, 0], pts[:, 1], "o", ms=4, color=PINN, label="16 displacement points (inverse problem)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.02), fontsize=8)
    ax.set_title("Case 1: known load (forward) and unknown E, nu (inverse)", loc="left", fontsize=10)

    ax = axs[1]
    plate(ax)
    y = np.linspace(1.5, L - 1.5, 12)
    for yi, pi in zip(y, p_true(y)):
        ax.annotate("", xy=(L + pi * ARROW, yi), xytext=(L, yi), arrowprops=dict(arrowstyle="-|>", lw=1))
    ax.text(L + 16, L - 4, "unknown\nload p(y)", ha="center", fontsize=8)
    ax.text(L / 2, L + 1.5, "free", ha="center", va="bottom", fontsize=8)
    sp = sensor_points()
    ax.plot(sp[:, 0], sp[:, 1], "s", ms=6, mfc="white", mec=PINN, mew=1.5, label="12 strain rosettes")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.02), fontsize=8)
    ax.set_title("Case 2: unknown load, sparse strain data", loc="left", fontsize=10)

    fig.text(0.02, 0.02, f"Quarter model, a = {A:g} mm, L = {L:g} mm, plane stress, E = 210 GPa, nu = 0.3, "
             "S = 100 MPa. Arrow length proportional to the edge traction.", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(figures_dir("1_problem") / "problem_setup.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
