"""Shared plot style and small I/O helpers for the summary scripts."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXACT, FEA, FEA_LIN, PINN, DATA = "black", "tab:blue", "tab:gray", "tab:orange", "tab:purple"


def set_style() -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "legend.frameon": False, "savefig.dpi": 200})


def read_csv(path: Path) -> list[dict]:
    with open(path) as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def _num(v: str):
    try:
        return float(v)
    except ValueError:
        return v
