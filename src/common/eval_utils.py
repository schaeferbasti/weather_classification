"""
Evaluation utilities that reproduce the KNN part of
``FindOptimalSequence_PlusSmooth_MyCV_20190501.m`` / ``recognition_error.m``
(Sokolov et al., 2020, JTECH, doi:10.1175/JTECH-D-19-0120.1).

MATLAB reference:
    fitcknn(X, y, 'Distance','sEuclidean', 'NumNeighbors',49, 'DistanceWeight','Equal',
            'StandardizeData',1)   (defaults: IncludeTies=false, BreakTies='smallest',
                                    Prior='empirical', NSMethod='exhaustive')
    "MyCrossValWithoutTimeCorrelations": 10 contiguous blocks in time order
    recognition_error.m: mean over classes of the per-class omission error (= TOE)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn import metrics


# ---------------------------------------------------------------------------
# KNN exactly like MATLAB fitcknn/predict with the options used in the paper
# ---------------------------------------------------------------------------
def matlab_knn_predict(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        n_neighbors: int = 49,
        standardize: bool = True,
) -> np.ndarray:
    """Predict like MATLAB ``predict(fitcknn(...), X_test)``.

    * StandardizeData=1: z-score with mean/std (N-1) of the *training* data.
    * 'sEuclidean' on standardized data == Euclidean on z-scores.
    * IncludeTies=false: among neighbours at the same distance, the training sample
      with the smallest index (i.e. earliest in time) is taken first.
    * Equal weights, empirical prior -> plain majority vote.
    * BreakTies='smallest': a tie in the vote goes to the smallest class label.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train)
    if X_train.ndim == 1:
        X_train, X_test = X_train[:, None], X_test[:, None]

    if standardize:
        mu = X_train.mean(axis=0)
        sigma = X_train.std(axis=0, ddof=1)
        sigma[~(sigma > 0)] = 1.0
        X_train = (X_train - mu) / sigma
        X_test = (X_test - mu) / sigma

    k = min(int(n_neighbors), X_train.shape[0])
    dist = cdist(X_test, X_train, metric="sqeuclidean")

    # k nearest neighbours with "smallest index first" tie handling
    kth = np.partition(dist, k - 1, axis=1)[:, k - 1:k]
    closer = dist < kth
    equal = dist == kth
    n_missing = k - closer.sum(axis=1, keepdims=True)
    chosen = closer | (equal & (np.cumsum(equal, axis=1) <= n_missing))

    classes = np.unique(y_train)  # sorted -> argmax picks the smallest label on vote ties
    votes = np.stack([(chosen & (y_train == c)).sum(axis=1) for c in classes], axis=1)
    return classes[np.argmax(votes, axis=1)]


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
def block_kfold_indices(n_samples: int, n_folds: int = 10):
    """MATLAB ``MyCrossValWithoutTimeCorrelations``: contiguous, unshuffled blocks.

    MATLAB: MyIndexValidation = fix(n*(k-1)/K+1) : fix(n*k/K)   (1-based)
    """
    all_idx = np.arange(n_samples)
    for k in range(1, n_folds + 1):
        start, stop = (n_samples * (k - 1)) // n_folds, (n_samples * k) // n_folds
        val = all_idx[start:stop]
        cal = np.concatenate([all_idx[:start], all_idx[stop:]])
        yield cal, val


def time_block_edges(times, n_folds: int = 10) -> pd.DataFrame:
    """Start/end time of each ``block_kfold_indices`` block of a chronologically sorted series.

    Saving these lets other datasets (e.g. hourly CERRA rows) reuse exactly the Phase-0 blocks.
    """
    times = pd.DatetimeIndex(times)
    if not times.is_monotonic_increasing:
        raise ValueError("times must be sorted chronologically")
    rows = [{"block": k, "start": times[val[0]], "end": times[val[-1]], "n_rows": len(val)}
            for k, (_, val) in enumerate(block_kfold_indices(len(times), n_folds), start=1)]
    return pd.DataFrame(rows)


def assign_time_blocks(times, edges: pd.DataFrame) -> np.ndarray:
    """Block number (1..K) of every time stamp; a time belongs to the last block that starts at or before it.

    Times before the first block get block 1 and times after the last block the last block number.
    """
    starts = pd.DatetimeIndex(edges["start"]).values
    idx = np.searchsorted(starts, pd.DatetimeIndex(times).values, side="right")
    return edges["block"].to_numpy()[np.clip(idx - 1, 0, len(starts) - 1)]


def knn_block_cv_predict(
        X: np.ndarray,
        y: np.ndarray,
        n_folds: int = 10,
        n_neighbors: int = 49,
) -> np.ndarray:
    """Out-of-fold predictions for every sample (``response_cv_i_j`` in MATLAB).
    ``X``/``y`` must be in chronological order. ``n_folds=1`` -> resubstitution."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if n_folds <= 1:
        return matlab_knn_predict(X, y, X, n_neighbors)
    y_cv = np.empty_like(y)
    for cal, val in block_kfold_indices(len(y), n_folds):
        y_cv[val] = matlab_knn_predict(X[cal], y[cal], X[val], n_neighbors)
    return y_cv


# ---------------------------------------------------------------------------
# Resampling of the "others" class (MATLAB lines 443-452)
# ---------------------------------------------------------------------------
def resample_others(y: np.ndarray, n_others: int | None, rng: np.random.Generator) -> np.ndarray:
    """Positions of a reduced data set: ``n_others`` random samples of class 0 plus ALL
    event samples, returned sorted, i.e. still in chronological order (needed for the
    block cross-validation). ``n_others=None`` keeps everything (MATLAB: inf).

    MATLAB draws ~N_retained_others "others" via a stratified cvpartition hold-out
    (e.g. 999-1001 samples); here exactly ``n_others`` are drawn.
    """
    y = np.asarray(y)
    if n_others is None:
        return np.arange(len(y))
    others = np.flatnonzero(y == 0)
    if n_others > len(others):
        raise ValueError(f"n_others={n_others} is larger than the number of 'others' samples ({len(others)}).")
    kept = rng.choice(others, size=n_others, replace=False)
    return np.sort(np.concatenate([kept, np.flatnonzero(y != 0)]))


# ---------------------------------------------------------------------------
# Quality parameters (paper Table 2)
# ---------------------------------------------------------------------------
def recognition_error(y_pred, y_true, prior=None):
    """Port of ``recognition_error.m``.

    Returns ``(total_error, error_type_i)`` where ``error_type_i[c]`` is the omission
    error of class c (classes = unique true labels) and ``total_error`` the prior-weighted
    mean (uniform prior by default) == total omission error (TOE).
    """
    y_pred, y_true = np.asarray(y_pred).ravel(), np.asarray(y_true).ravel()
    classes = np.unique(y_true)
    err = np.array([np.mean(y_pred[y_true == c] != c) for c in classes])
    prior = np.full(len(classes), 1.0 / len(classes)) if prior is None else np.asarray(prior) / np.sum(prior)
    return float(np.sum(err * prior)), err


def calc_total_omission_error(y_true, y_pred):
    """TOE = mean over (true) classes of the omission error (= 1 - macro recall)."""
    return recognition_error(y_pred, y_true)[0]


def classification_quality(y_true, y_pred, labels=None) -> dict:
    """TOE, TCE and Cohen's kappa as in paper Table 2.

    Checked against paper Fig. 4 / Table 5: kappa is the ordinary Cohen's kappa of the
    (count) confusion matrix, CE is column-normalised (1 - user's accuracy).
    """
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    if labels is None:
        labels = np.unique(y_true)
    cm = metrics.confusion_matrix(y_true, y_pred, labels=labels)
    return quality_from_confusion_matrix(cm) | {"cm": cm}


def quality_from_confusion_matrix(cm: np.ndarray) -> dict:
    cm = np.asarray(cm, dtype=float)
    row, col, n = cm.sum(axis=1), cm.sum(axis=0), cm.sum()
    diag = np.diag(cm)
    with np.errstate(invalid="ignore", divide="ignore"):
        oe = 1.0 - diag / row  # omission error per true class
        ce = 1.0 - diag / col  # commission error per predicted class
    po = diag.sum() / n
    pe = np.sum(row * col) / n ** 2
    return {
        "TOE": float(np.nanmean(oe[row > 0])),
        "TCE": float(np.nanmean(ce[col > 0])),
        "kappa": float((po - pe) / (1.0 - pe)),
        "OE": oe,
        "CE": ce,
    }


def _eval_one(X, y, idx, labels, n_folds, n_neighbors):
    y_cv = knn_block_cv_predict(X[idx], y[idx], n_folds=n_folds, n_neighbors=n_neighbors)
    return classification_quality(y[idx], y_cv, labels=labels)


def evaluate_feature_set(
        X: pd.DataFrame,
        y: pd.Series,
        features: list[str],
        n_others: int | None = 1000,
        n_resamples: int = 100,
        n_folds: int = 10,
        n_neighbors: int = 49,
        random_state: int = 0,
        percentiles: tuple[float, float] = (2.5, 97.5),
        n_jobs: int = -1,
) -> dict:
    """Paper Sec. 5 / Tables 5 & 7 / Figs. 4 & 7: re-sample the others class ``n_resamples``
    times (paper: 100), block-CV KNN each time, return TOE/TCE/kappa per resample, their
    mean/median/percentile interval and the confusion matrix summed over all resamples.
    (The paper does not say how the intervals were computed; percentiles are an assumption.)
    """
    from joblib import Parallel, delayed

    Xv, yv = X[features].to_numpy(dtype=float), y.to_numpy()
    labels = np.unique(yv)
    rng = np.random.default_rng(random_state)
    resamples = [resample_others(yv, n_others, rng) for _ in range(n_resamples)]
    res = Parallel(n_jobs=n_jobs)(
        delayed(_eval_one)(Xv, yv, idx, labels, n_folds, n_neighbors) for idx in resamples
    )
    per = pd.DataFrame([{k: r[k] for k in ("TOE", "TCE", "kappa")} for r in res])
    lo, hi = percentiles
    summary = pd.DataFrame({
        "low": per.quantile(lo / 100), "mean": per.mean(), "median": per.median(), "high": per.quantile(hi / 100)
    })
    cm = sum(r["cm"] for r in res)
    return {"features": features, "per_resample": per, "summary": summary, "cm": cm,
            "pooled": quality_from_confusion_matrix(cm), "labels": labels}


# ---------------------------------------------------------------------------
# Legacy proxy-model evaluation (AutoGluon split + unscaled sklearn KNN).
# NOT used by the Sokolov reproduction; kept so older experiments still run.
# ---------------------------------------------------------------------------
def evaluate_other_proxy_model(
        X: pd.DataFrame,
        y: pd.Series,
        time_limit: int | None = None,
        random_state: int = 42,
        n_train_subsample: int | None = 10_000,
        n_val_fraction: float = 0.33,
) -> float | None:
    """Returns the TOE (an ERROR: lower is better) of a random stratified hold-out."""
    from autogluon.core.data import LabelCleaner
    from autogluon.core.utils import generate_train_test_split
    from autogluon.features import AutoMLPipelineFeatureGenerator
    from sklearn.neighbors import KNeighborsClassifier

    problem_type = "multiclass"
    verbosity: int = 0

    X, y = X.copy(), y.copy()
    X_train, X_val, y_train, y_val = generate_train_test_split(
        X=X, y=y, test_size=n_val_fraction, random_state=random_state, problem_type=problem_type
    )
    del X, y
    if (n_train_subsample is not None) and (len(X_train) > n_train_subsample):
        drop_ratio = 1.0 - n_train_subsample / len(X_train)
        X_train, _, y_train, _ = generate_train_test_split(
            X=X_train, y=y_train, problem_type=problem_type, random_state=random_state, test_size=drop_ratio
        )

    feature_generator, label_cleaner = (
        AutoMLPipelineFeatureGenerator(verbosity=verbosity),
        LabelCleaner.construct(problem_type=problem_type, y=y_train, verbose=verbosity > 1),
    )
    X_train, y_train = feature_generator.fit_transform(X_train), label_cleaner.transform(y_train)
    X_val, y_val = feature_generator.transform(X_val), label_cleaner.transform(y_val)

    clf = KNeighborsClassifier(n_neighbors=49)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    return float(calc_total_omission_error(y_val, y_pred))
