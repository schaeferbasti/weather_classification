"""
Regularized greedy (sequential forward) feature selection of Sokolov et al. (2020),
KNN variant, ported from ``FindOptimalSequence_PlusSmooth_MyCV_20190501.m``.

Two aggregation schemes are available:

* ``regularized_sfs``  - what the MATLAB code does (lines 425-743): at every step i the
  "others" class is re-sampled ``n_resamples`` times; for each resample the best next
  feature (minimum block-CV TOE) is found; the feature chosen most often (``mode``,
  ties -> lowest column index) is appended; its error is the mean TOE of the resamples
  that chose it. Stops when the error increases (``stop_on_increase``) or after
  ``max_steps`` (MATLAB ``ExitAtStep``).
* ``fig2_sfs``  - what paper Fig. 2 / Sec. 5 describes: one complete greedy sequence per
  resample, then the most probable sequence is found level by level (mode of the 1st
  features, keep those sequences, mode of the 2nd features, ...; random choice on ties).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.feature_selection.fs_utils import timed_out
from src.model_eval.eval_utils import (
    classification_quality,
    knn_block_cv_predict,
    matlab_knn_predict,
    recognition_error,
    resample_others,
)


@dataclass
class SelectionResult:
    summary: pd.DataFrame  # one row per selected feature
    details: list = field(default_factory=list)  # per step / per resample information
    stopped_on_increase: bool = False


def _cv_toe(X, y, idx, cols, n_folds, n_neighbors):
    """Block-CV TOE of feature columns ``cols`` on the resample ``idx``."""
    Xs, ys = X[np.ix_(idx, cols)], y[idx]
    y_cv = knn_block_cv_predict(Xs, ys, n_folds=n_folds, n_neighbors=n_neighbors)
    return recognition_error(y_cv, ys)[0], y_cv.astype(np.int8)


def _resub_toe(X, y, idx, cols, n_neighbors):
    """Error without cross-validation (MATLAB ``OptimalAccuraciesPrior``)."""
    Xs, ys = X[np.ix_(idx, cols)], y[idx]
    return recognition_error(matlab_knn_predict(Xs, ys, Xs, n_neighbors), ys)[0]


def _check_resampling(y, n_others, n_resamples):
    n_avail = int(np.sum(y == 0))
    if n_others is None or n_others == np.inf:
        if n_resamples != 1:
            raise ValueError("n_resamples must be 1 when all 'others' are retained (n_others=None).")
        return None
    if n_others > n_avail:
        raise ValueError(f"n_others={n_others} > available 'others' ({n_avail}).")
    return int(n_others)


def regularized_sfs(
        X: pd.DataFrame,
        y: pd.Series,
        n_others: int | None = 1000,
        n_resamples: int = 49,
        max_steps: int = 10,
        stop_on_increase: bool = True,
        n_folds: int = 10,
        n_neighbors: int = 49,
        random_state: int = 0,
        n_jobs: int = -1,
        time_limit: float | None = None,
        log: Callable[[str], None] = print,
) -> SelectionResult:
    """MATLAB-faithful regularized greedy selection. ``X``/``y`` must be in time order."""
    start = time.monotonic()
    names = list(X.columns)
    Xv, yv = X.to_numpy(dtype=float), y.to_numpy()
    labels = np.unique(yv)
    n_others = _check_resampling(yv, n_others, n_resamples)
    rng = np.random.default_rng(random_state)
    n_feat = len(names)

    selected: list[int] = []
    rows, details = [], []
    stopped = False
    with Parallel(n_jobs=n_jobs) as parallel:
        for step in range(1, min(max_steps, n_feat) + 1):
            if timed_out(time_limit, start):
                log("Time limit reached.")
                break
            resamples = [resample_others(yv, n_others, rng) for _ in range(n_resamples)]
            candidates = [j for j in range(n_feat) if j not in selected]
            tasks = [(r, j) for r in range(n_resamples) for j in candidates]
            out = parallel(
                delayed(_cv_toe)(Xv, yv, resamples[r], selected + [j], n_folds, n_neighbors) for r, j in tasks
            )
            err = np.full((n_resamples, n_feat), np.nan)
            ycv = {}
            for (r, j), (e, yc) in zip(tasks, out):
                err[r, j] = e
                ycv[r, j] = yc

            best = np.array([int(np.nanargmin(err[r])) for r in range(n_resamples)])  # first minimum
            best_err = err[np.arange(n_resamples), best]
            resub = np.array(parallel(
                delayed(_resub_toe)(Xv, yv, resamples[r], selected + [best[r]], n_neighbors)
                for r in range(n_resamples)
            ))
            for r in range(n_resamples):
                log(f"  step {step}, resample {r + 1}: '{names[best[r]]}' TOE={best_err[r]:.6f}")

            counts = np.bincount(best, minlength=n_feat)
            mode_j = int(np.argmax(counts))  # MATLAB mode(): smallest index on ties
            chose = best == mode_j
            step_err = float(np.mean(best_err[chose]))
            step_resub = float(np.mean(resub[chose]))
            cm = sum(
                classification_quality(yv[resamples[r]], ycv[r, mode_j], labels=labels)["cm"]
                for r in np.flatnonzero(chose)
            )
            choices = {names[j]: int(c) for j, c in enumerate(counts) if c > 0}
            log(f"Step {step}: '{names[mode_j]}' chosen by {counts[mode_j]}/{n_resamples} resamples "
                f"-> TOE={step_err:.4f} (resubstitution {step_resub:.4f}); choices={choices}")
            log("  pooled confusion matrix (rows=true, cols=pred, classes "
                f"{labels.tolist()}):\n{cm}")
            details.append({
                "step": step, "choices": choices, "errors": err, "best": best, "best_err": best_err,
                "resub": resub, "cm": cm, "feature_names": names,
            })

            if stop_on_increase and rows and step_err > rows[-1]["error"]:
                log("Stop iterations: error increased.")
                stopped = True
                break

            selected.append(mode_j)
            rows.append({
                "step": step, "feature": names[mode_j], "error": step_err, "accuracy": 1.0 - step_err,
                "resub_error": step_resub, "votes": int(counts[mode_j]), "n_resamples": n_resamples,
                "error_std": float(np.std(best_err[chose])),
            })

    return SelectionResult(pd.DataFrame(rows), details, stopped)


# ---------------------------------------------------------------------------
# Paper Fig. 2 variant
# ---------------------------------------------------------------------------
def _greedy_single(X, y, idx, max_steps, stop_on_increase, n_folds, n_neighbors):
    selected, errors = [], []
    for _ in range(min(max_steps, X.shape[1])):
        cand = [j for j in range(X.shape[1]) if j not in selected]
        errs = [_cv_toe(X, y, idx, selected + [j], n_folds, n_neighbors)[0] for j in cand]
        b = int(np.argmin(errs))
        if stop_on_increase and errors and errs[b] > errors[-1]:
            break
        selected.append(cand[b])
        errors.append(errs[b])
    return selected, errors


def fig2_sfs(
        X: pd.DataFrame,
        y: pd.Series,
        n_others: int | None = 1000,
        n_resamples: int = 49,
        max_steps: int = 10,
        stop_on_increase: bool = True,
        n_folds: int = 10,
        n_neighbors: int = 49,
        random_state: int = 0,
        n_jobs: int = -1,
        log: Callable[[str], None] = print,
) -> SelectionResult:
    names = list(X.columns)
    Xv, yv = X.to_numpy(dtype=float), y.to_numpy()
    n_others = _check_resampling(yv, n_others, n_resamples)
    rng = np.random.default_rng(random_state)
    resamples = [resample_others(yv, n_others, rng) for _ in range(n_resamples)]
    seqs = Parallel(n_jobs=n_jobs)(
        delayed(_greedy_single)(Xv, yv, idx, max_steps, stop_on_increase, n_folds, n_neighbors)
        for idx in resamples
    )
    for r, (s, e) in enumerate(seqs):
        log(f"  resample {r + 1}: " + ", ".join(f"{names[j]}({v:.3f})" for j, v in zip(s, e)))

    subset = list(range(n_resamples))
    rows = []
    for level in range(max_steps):
        alive = [r for r in subset if len(seqs[r][0]) > level]
        if not alive:
            break
        feats = np.array([seqs[r][0][level] for r in alive])
        counts = np.bincount(feats, minlength=len(names))
        winners = np.flatnonzero(counts == counts.max())
        win = int(rng.choice(winners)) if len(winners) > 1 else int(winners[0])  # paper: random choice
        subset = [r for r in alive if seqs[r][0][level] == win]
        errs = np.array([seqs[r][1][level] for r in subset])
        rows.append({"step": level + 1, "feature": names[win], "error": float(errs.mean()),
                     "accuracy": float(1 - errs.mean()), "votes": int(counts[win]),
                     "n_sequences": len(alive), "error_std": float(errs.std())})
        log(f"Level {level + 1}: '{names[win]}' ({counts[win]}/{len(alive)} sequences), TOE={errs.mean():.4f}")
    return SelectionResult(pd.DataFrame(rows), [{"sequences": seqs, "feature_names": names}])


# ---------------------------------------------------------------------------
# Legacy proxy-model SFS (kept for older experiments)
# ---------------------------------------------------------------------------
def sfs(X: pd.DataFrame, y: pd.Series, time_limit: int, max_features: int, random_state: int):
    """Plain greedy SFS with the AutoGluon proxy model. The proxy returns an ERROR (TOE),
    so the best feature is the one with the LOWEST score (was ``>`` before = worst feature)."""
    from src.model_eval.eval_utils import evaluate_other_proxy_model

    start_time = time.monotonic()
    current_features, values = [], []
    available_features = list(X.columns)
    while len(current_features) < max_features and available_features:
        if timed_out(time_limit, start_time):
            break
        best_score, best_feature = np.inf, None
        for feature in available_features:
            if timed_out(time_limit, start_time):
                break
            time_to_fit = None
            if time_limit is not None:
                time_to_fit = max(0.0, (time_limit - (time.monotonic() - start_time)) * 0.9)
            score = evaluate_other_proxy_model(X=X[[*current_features, feature]], y=y,
                                               time_limit=time_to_fit, random_state=random_state)
            if score is not None and score < best_score:
                best_score, best_feature = score, feature
        if best_feature is None:
            break
        current_features.append(best_feature)
        available_features.remove(best_feature)
        values.append(best_score)  # TOE of the model after adding this feature
    return [{"feature": str(f), "value": float(v)} for f, v in zip(current_features, values)]
