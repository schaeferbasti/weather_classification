"""Uncertainty of TOE from the small number of event days: bootstrap over days.

Hours of one day are strongly dependent (an event lasts several hours), so whole days are resampled. The
resampling of the "others" class in the experiments only shows the effect of the random draws; this shows
how much the result could change with another set of event days of the same kind.

``paired_toe_difference`` compares two predictions of the SAME hours (e.g. the Phase-1 set and the Phase-1 set
plus one predictor block), so the day-to-day variation that both share cancels out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _day_counts(y, predicted, days) -> pd.DataFrame:
    y = np.asarray(y, dtype=int)
    predicted = np.asarray(predicted, dtype=bool)
    frame = pd.DataFrame({"day": pd.DatetimeIndex(days).normalize(), "event": y == 1, "other": y == 0,
                          "miss": (y == 1) & ~predicted, "false_alarm": (y == 0) & predicted})
    return frame.groupby("day")[["event", "other", "miss", "false_alarm"]].sum()


def _toe(counts: np.ndarray) -> np.ndarray:
    """TOE from summed [event, other, miss, false_alarm] counts (last axis)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * (counts[..., 2] / counts[..., 0] + counts[..., 3] / counts[..., 1])


def day_weights(n_days: int, n_boot: int, seed: int) -> np.ndarray:
    """How often each day is drawn in each bootstrap sample (rows sum to n_days)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_days, np.full(n_days, 1.0 / n_days), size=n_boot)


def toe_interval(y, predicted, days, n_boot: int = 2000, seed: int = 0, level: float = 95.0) -> dict:
    """TOE of one prediction with a percentile interval from resampling days."""
    counts = _day_counts(y, predicted, days).to_numpy(dtype=float)
    boot = _toe(day_weights(len(counts), n_boot, seed) @ counts)
    boot = boot[np.isfinite(boot)]  # a sample without any event day has no TOE
    tail = (100.0 - level) / 2.0
    return {"TOE": float(_toe(counts.sum(axis=0))), "low": float(np.percentile(boot, tail)),
            "high": float(np.percentile(boot, 100.0 - tail)), "n_days": len(counts)}


def paired_toe_difference(y, predicted_a, predicted_b, days, n_boot: int = 2000, seed: int = 0,
                          level: float = 95.0) -> dict:
    """TOE(b) - TOE(a) on the same hours, with a percentile interval from resampling days (the same days for
    a and b in every sample). Negative = b is better. ``share_b_better`` is the fraction of samples with b better.
    """
    a = _day_counts(y, predicted_a, days)
    b = _day_counts(y, predicted_b, days).loc[a.index]
    weights = day_weights(len(a), n_boot, seed)
    diff = _toe(weights @ b.to_numpy(dtype=float)) - _toe(weights @ a.to_numpy(dtype=float))
    diff = diff[np.isfinite(diff)]
    tail = (100.0 - level) / 2.0
    full = float(_toe(b.to_numpy(float).sum(axis=0)) - _toe(a.to_numpy(float).sum(axis=0)))
    return {"diff": full, "low": float(np.percentile(diff, tail)), "high": float(np.percentile(diff, 100.0 - tail)),
            "share_b_better": float((diff < 0).mean()), "n_days": len(a)}
