"""Windows of past hours for the time-series classifiers of Phase 3 (MiniRocket, KNN-DTW, MOMENT, Mantis).

The window of hour ``t`` holds the predictor values of hours ``t - WINDOW_HOURS + 1 .. t`` (past and present only,
so the models could also be used for forecasting). The dataset is hourly without gaps (2013-07-01 00:00 ..
2014-09-15 23:00, checked by ``check_hourly``); the first hours of the record have no full history, so their window
is padded with the first available hour.

Windows contain predictors only, never labels. Near the start of a block a window reaches into the previous block;
that is the same as for the 3-h tendency predictors of the tabular models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.phase3.settings import WINDOW_HOURS

_CACHE: dict = {}


def check_hourly(df: pd.DataFrame) -> None:
    steps = pd.to_datetime(df["valid_time"]).diff().dropna()
    assert (steps == pd.Timedelta("1h")).all(), "dataset is not a gap-free hourly series in row order"


def make_windows(df: pd.DataFrame, features: list[str], hours: int = WINDOW_HOURS) -> np.ndarray:
    """Array (n_rows, n_features, hours), row ``i`` = window ending at row ``i`` (oldest hour first)."""
    key = (id(df), len(df), tuple(features), hours)
    if key not in _CACHE:
        check_hourly(df)
        values = df[features].to_numpy(dtype=np.float32)  # (n, c)
        padded = np.concatenate([np.repeat(values[:1], hours - 1, axis=0), values])  # (n + hours - 1, c)
        index = np.arange(len(df))[:, None] + np.arange(hours)[None, :]  # (n, hours) into padded
        _CACHE.clear()  # one window array at a time is enough (one event / predictor set per task)
        _CACHE[key] = np.ascontiguousarray(padded[index].transpose(0, 2, 1))
    return _CACHE[key]


class ChannelScaler:
    """Standardise every channel with the mean / std of the training windows (no information from test rows)."""

    def fit(self, windows: np.ndarray):
        self.mean = windows.mean(axis=(0, 2), keepdims=True)
        self.std = windows.std(axis=(0, 2), keepdims=True)
        self.std[self.std == 0] = 1.0
        return self

    def transform(self, windows: np.ndarray) -> np.ndarray:
        return ((windows - self.mean) / self.std).astype(np.float32)
