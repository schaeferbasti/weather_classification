"""Repository folders. Every phase keeps its own data and results: ``data/phase<N>/``, ``results/phase<N>/``."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_dir(phase: int) -> Path:
    return REPO_ROOT / "data" / f"phase{phase}"


def results_dir(phase: int) -> Path:
    return REPO_ROOT / "results" / f"phase{phase}"
