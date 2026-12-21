"""Output folders.

All scripts write to ``<root>/results`` and ``<root>/figures``. ``<root>`` is the
repository folder, or the folder given in the environment variable ``KIRSCH_OUT``
(used for quick test runs, so the committed full-run results are not overwritten).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def output_root() -> Path:
    env = os.environ.get("KIRSCH_OUT")
    return Path(env).resolve() if env else REPO_ROOT


def results_dir(sub: str | None = None) -> Path:
    d = output_root() / "results"
    if sub:
        d = d / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


def figures_dir(sub: str | None = None) -> Path:
    d = output_root() / "figures"
    if sub:
        d = d / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


def require(path: Path, how: str) -> Path:
    """Exit with a clear message if an input produced by an earlier script is missing."""
    if not path.exists():
        sys.exit(f"Missing input: {path}\nRun first: {how}")
    return path


def guard_quick_run(quick: bool) -> None:
    """Quick runs must not overwrite the committed full-run results."""
    if quick and "KIRSCH_OUT" not in os.environ:
        sys.exit("--quick writes short-training results. Set KIRSCH_OUT to a separate folder, e.g.\n"
                 "  KIRSCH_OUT=quick_run python scripts/<script>.py --quick\n"
                 "or run everything with:  bash run_all.sh --quick")
