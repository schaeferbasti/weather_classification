"""Nested block cross-validation (Planning.md Section 1.4) for one outer block.

For one outer test block ``k``, one classifier configuration and one predictor list per part, this computes

* **inner scores**: within the 9 training blocks, leave one block out at a time; the model is trained on the other
  8 blocks and scores the left-out block. Pooled over the 9 inner blocks, every training hour gets one inner score.
  These scores are used only for choices (threshold, number of predictors, hyperparameters, classifier).
* **outer scores**: the model trained on all 9 training blocks scores the test block ``k``.

Every fit uses the Phase-1 resampling (all events + the same number of random "others") and averages the score over
``n_resamples`` draws. The draws depend only on (seed, draw, outer block, inner block), so every classifier,
predictor list and hyperparameter setting sees the same training rows: all comparisons are paired.

"Score" is P(event) for probabilistic classifiers and the decision value for the SVM; thresholds are chosen on the
same scale (see ``best_threshold``).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from src.common.binary_experiment import resample_training

OUTER = 0  # "inner block" index used for the outer fit in the seed


def draw_rng(seed: int, draw: int, outer_block: int, inner_block: int) -> np.random.Generator:
    """Random draws of the "others" class; identical for every model and configuration."""
    return np.random.default_rng([seed, draw, outer_block, inner_block, 11])


def averaged_scores(df: pd.DataFrame, target: str, features: list[str], train: np.ndarray, test: np.ndarray,
                    make_model: Callable, n_resamples: int, seed: int, outer_block: int, inner_block: int,
                    others_ratio: float = 1.0) -> np.ndarray:
    """Mean score of ``test`` rows over ``n_resamples`` models, each fitted on one resampled draw of ``train`` rows."""
    y = df[target].to_numpy(dtype=int)
    X = df[features]
    total = np.zeros(len(test))
    for r in range(n_resamples):
        rows = train[resample_training(y[train], draw_rng(seed, r, outer_block, inner_block), others_ratio=others_ratio)]
        model = make_model(seed + r)
        model.fit(X.iloc[rows], y[rows])
        total += model.score(X.iloc[test])
    return total / n_resamples


def nested_scores(df: pd.DataFrame, target: str, outer_block: int, make_model: Callable,
                  features: Callable[[int], list[str]] | list[str], n_resamples: int, seed: int = 0,
                  with_inner: bool = True) -> dict:
    """Inner (pooled over the 9 inner blocks) and outer scores for one outer block.

    ``features`` is a list, or a function of the inner block (``OUTER`` = 0 for the fit on all 9 training blocks)
    returning the predictors of that part, e.g. a selection made on that part's training rows only.

    Returns positions (into ``df``) and scores: ``inner_rows``, ``inner_scores`` (empty without ``with_inner``),
    ``outer_rows``, ``outer_scores``.
    """
    blocks = df["block"].to_numpy()
    feats = features if callable(features) else (lambda _part: features)
    outer_test = np.flatnonzero(blocks == outer_block)
    outer_train = np.flatnonzero(blocks != outer_block)
    result = {"outer_rows": outer_test,
              "outer_scores": averaged_scores(df, target, feats(OUTER), outer_train, outer_test, make_model,
                                              n_resamples, seed, outer_block, OUTER)}
    inner_rows, inner_scores = [], []
    if with_inner:
        for inner_block in np.unique(blocks[outer_train]):
            test = np.flatnonzero(blocks == inner_block)
            train = np.flatnonzero((blocks != inner_block) & (blocks != outer_block))
            inner_rows.append(test)
            inner_scores.append(averaged_scores(df, target, feats(int(inner_block)), train, test, make_model,
                                                n_resamples, seed, outer_block, int(inner_block)))
    result["inner_rows"] = np.concatenate(inner_rows) if inner_rows else np.array([], dtype=int)
    result["inner_scores"] = np.concatenate(inner_scores) if inner_scores else np.array([])
    return result


def toe(y: np.ndarray, predicted: np.ndarray) -> float:
    """Total omission error = mean of the miss rate of events and the false-alarm rate of others (Appendix G.4)."""
    y = np.asarray(y, dtype=int)
    predicted = np.asarray(predicted, dtype=bool)
    events, others = y == 1, y == 0
    return 0.5 * ((events & ~predicted).sum() / max(events.sum(), 1) + (others & predicted).sum() / max(others.sum(), 1))


def best_threshold(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Threshold with the lowest TOE for "event if score >= threshold", and that TOE.

    Every distinct score is a candidate; the returned threshold lies halfway between the chosen score and the next
    lower one, so it does not sit exactly on a training value. Ties go to the highest threshold (fewest alarms).
    """
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    values = np.unique(scores)[::-1]  # descending
    n_events, n_others = max((y == 1).sum(), 1), max((y == 0).sum(), 1)
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_y = scores[order], y[order]
    # number of rows with score >= v, and events among them
    n_alarm = np.searchsorted(-sorted_scores, -values, side="right")
    hits = np.concatenate([[0], np.cumsum(sorted_y)])[n_alarm]
    false_alarms = n_alarm - hits
    errors = 0.5 * ((n_events - hits) / n_events + false_alarms / n_others)
    i = int(np.argmin(errors))
    lower = values[i + 1] if i + 1 < len(values) else values[i] - 1.0
    return float((values[i] + lower) / 2.0), float(errors[i])
