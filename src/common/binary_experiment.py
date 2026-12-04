"""Phase-1 experiment: one-versus-others models with chronological block CV (Planning.md 1.3 steps 5-9, G.4).

For one event, one predictor set and one classifier:

1. **Outer CV:** the 10 contiguous time blocks (column ``block``, the Phase-0 blocks). Block k is held out
   completely; the other nine blocks are the training rows.
2. **Forward feature selection inside the training rows** (step 6): greedy, adding the predictor that
   minimises the TOE of an inner leave-one-block-out CV over the nine training blocks; stops when the TOE
   no longer decreases (at least ``min_features`` are always ranked, for the step-9 plot).
3. **Resampling of "others" inside the training rows** (Appendix G.3): all event rows plus a random draw of
   ``round(others_ratio x n_events)`` "other" rows (or a fixed ``n_others``). Repeated ``n_resamples`` times,
   as the 100 resamples of Sokolov et al. Imputation and scaling are fitted by the model on these rows only.
4. **Prediction of the untouched block at natural prevalence**; P(event) >= ``threshold`` -> event.
5. **Reporting** (step 8, Appendix G.4): P(event) is averaged over the resamples, so every hour is predicted
   once; this pooled out-of-fold 2x2 matrix (``cm``, counts and row percentages) gives TOE, TCE, kappa, TE/TA,
   OE/PA, CE/UA (``bagged``). The spread of the same measures over the single resamples is kept in
   ``resample_spread``; it shows only the effect of the random "others" draws, not the uncertainty from the
   small number of event days. (Phase 0 summed the matrices of all resamples instead, which multiplies every
   count by the number of resamples.)
6. **Decision boundary** (step 9): the pair that most often occupies the first two selection positions
   across the ten training folds; one boundary per fold, fitted on that fold's training rows only.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pandas as pd

from src.common.classifiers import make_model
from src.common.eval_utils import quality_from_confusion_matrix


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def resample_training(y: np.ndarray, rng: np.random.Generator, others_ratio: float | None = 1.0,
                      n_others: int | None = None) -> np.ndarray:
    """Positions of all events plus a random subset of "others" (sorted, i.e. still chronological).

    ``n_others`` (fixed number) takes precedence over ``others_ratio`` (others per event).
    Both None -> no resampling.
    """
    y = np.asarray(y)
    events, others = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if n_others is None and others_ratio is None:
        return np.arange(len(y))
    n = n_others if n_others is not None else int(round(others_ratio * len(events)))
    n = min(max(n, 1), len(others))
    return np.sort(np.concatenate([events, rng.choice(others, size=n, replace=False)]))


def binary_report(cm: np.ndarray) -> dict:
    """Paper-compatible measures (Appendix G.4) of a 2x2 matrix, rows = true [other, event], cols = predicted."""
    cm = np.asarray(cm, dtype=float)
    q = quality_from_confusion_matrix(cm)
    te = 1.0 - np.trace(cm) / cm.sum()
    return {
        "TOE": q["TOE"], "TCE": q["TCE"], "kappa": q["kappa"], "TE": te, "TA": 1.0 - te,
        "OE_other": q["OE"][0], "OE_event": q["OE"][1], "PA_other": 1 - q["OE"][0], "PA_event": 1 - q["OE"][1],
        "CE_other": q["CE"][0], "CE_event": q["CE"][1], "UA_other": 1 - q["CE"][0], "UA_event": 1 - q["CE"][1],
    }


def row_percentages(cm) -> np.ndarray:
    """Each row of the matrix in % of its true class (Appendix G.4)."""
    cm = np.asarray(cm, dtype=float)
    return 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)


def format_confusion(cm) -> str:
    """The 2x2 matrix as counts and row percentages, rows = true class, columns = predicted class."""
    cm, pct = np.asarray(cm, dtype=int), row_percentages(cm)
    lines = [f"    {'':14s}{'pred. other':>18s}{'pred. event':>18s}"]
    for k, name in enumerate(("true other", "true event")):
        lines.append(f"    {name:14s}" + "".join(f"{cm[k, j]:>9d} ({pct[k, j]:5.1f} %)" for j in range(2)))
    return "\n".join(lines)


def confusion(y_true, y_pred) -> np.ndarray:
    cm = np.zeros((2, 2), dtype=int)
    np.add.at(cm, (np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)), 1)
    return cm


def _seed(*keys) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(k) for k in keys]))


def fit_predict(model_name, params, X_train, y_train, X_test, seed) -> np.ndarray:
    """P(event) for ``X_test``. A training set with only one class predicts that class."""
    classes = np.unique(y_train)
    if len(classes) < 2:
        return np.full(len(X_test), float(classes[0]) if len(classes) else 0.0)
    model = make_model(model_name, params, seed=seed)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)


# ---------------------------------------------------------------------------
# Forward selection inside one outer training fold
# ---------------------------------------------------------------------------
def forward_selection(X: pd.DataFrame, y: np.ndarray, blocks: np.ndarray, features: list[str], model_name: str,
                      params: dict | None, resampling: dict, seed: int, threshold: float = 0.5,
                      max_steps: int | None = None, stop_on_increase: bool = True, min_features: int = 2) -> dict:
    """Greedy forward selection with an inner leave-one-block-out CV (minimises the pooled inner TOE).

    Every candidate is scored on the same inner splits and the same "others" draws, so differences come
    from the predictors only. Ties go to the earlier feature in ``features`` (as in Phase 0).
    Returns ``order`` (ranked features), ``scores`` (inner TOE after each step) and ``selected``.
    """
    inner_blocks = np.unique(blocks)
    splits = []
    for b in inner_blocks:
        tr, va = np.flatnonzero(blocks != b), np.flatnonzero(blocks == b)
        tr = tr[resample_training(y[tr], _seed(seed, b), **resampling)]
        splits.append((tr, va))

    def inner_toe(cols):
        pred = np.empty(len(y), dtype=int)
        for tr, va in splits:
            pred[va] = fit_predict(model_name, params, X.iloc[tr][cols], y[tr], X.iloc[va][cols], seed) >= threshold
        return binary_report(confusion(y, pred))["TOE"]

    max_steps = len(features) if max_steps is None else min(max_steps, len(features))
    order, scores, remaining = [], [], list(features)
    while remaining and len(order) < max_steps:
        trial = {c: inner_toe(order + [c]) for c in remaining}
        best = min(remaining, key=lambda c: trial[c])  # min() keeps the first of equal values
        if stop_on_increase and scores and trial[best] >= scores[-1] and len(order) >= min_features:
            break
        order.append(best)
        scores.append(trial[best])
        remaining.remove(best)
    best_len = int(np.argmin(scores)) + 1 if stop_on_increase else len(order)
    return {"order": order, "scores": scores, "selected": order[:max(best_len, 1)]}


# ---------------------------------------------------------------------------
# One experiment
# ---------------------------------------------------------------------------
def run_experiment(df: pd.DataFrame, target: str, features: list[str], model_name: str, params: dict | None = None,
                   n_resamples: int = 20, others_ratio: float | None = 1.0, n_others: int | None = None,
                   feature_selection: str = "forward", fs_model: str | None = None, threshold: float = 0.5,
                   seed: int = 0, percentiles=(2.5, 97.5), verbose: bool = True) -> dict:
    """Run steps 5-8 for one (event, predictor set, classifier). ``df`` must contain ``block``,
    ``valid_time``, ``target`` and ``features``, sorted chronologically.

    feature_selection: "forward" (selected subset is used) or "none" (all features are used; a 2-step
    forward ranking is still computed for the decision-boundary plot).
    fs_model: classifier used inside the selection (default: the same as ``model_name``).
    """
    df = df.sort_values("valid_time").reset_index(drop=True)
    X, y, blocks = df[features], df[target].to_numpy(dtype=int), df["block"].to_numpy()
    resampling = {"others_ratio": others_ratio, "n_others": n_others}
    fs_model = fs_model or model_name
    fs_params = params if fs_model == model_name else None
    folds = np.unique(blocks)
    t0 = time.time()

    selections = {}
    for k in folds:
        tr = np.flatnonzero(blocks != k)
        sel = forward_selection(X.iloc[tr].reset_index(drop=True), y[tr], blocks[tr], features, fs_model, fs_params,
                                resampling, seed=seed + 1000 * int(k), threshold=threshold,
                                max_steps=None if feature_selection == "forward" else 2)
        if feature_selection != "forward":
            sel["selected"] = list(features)
        selections[int(k)] = sel
        if verbose:
            print(f"    fold {k:2d}: selected {sel['selected']} (inner TOE {sel['scores'][len(sel['selected']) - 1]:.3f})"
                  if feature_selection == "forward" else f"    fold {k:2d}: ranking {sel['order']}", flush=True)

    proba = np.full((n_resamples, len(y)), np.nan)
    for r in range(n_resamples):
        for k in folds:
            tr, te = np.flatnonzero(blocks != k), np.flatnonzero(blocks == k)
            tr = tr[resample_training(y[tr], _seed(seed, r, k, 7), **resampling)]
            cols = selections[int(k)]["selected"]
            proba[r, te] = fit_predict(model_name, params, X.iloc[tr][cols], y[tr], X.iloc[te][cols], seed + r)

    cms = np.stack([confusion(y, proba[r] >= threshold) for r in range(n_resamples)])
    per_resample = pd.DataFrame([binary_report(cm) for cm in cms])
    p_mean = proba.mean(axis=0)
    cm_bagged = confusion(y, p_mean >= threshold)
    lo, hi = percentiles
    spread = {
        stat: {"mean": float(per_resample[stat].mean()), "median": float(per_resample[stat].median()),
               "low": float(np.percentile(per_resample[stat], lo)), "high": float(np.percentile(per_resample[stat], hi))}
        for stat in per_resample.columns
    }
    first_two = Counter(frozenset(s["order"][:2]) for s in selections.values() if len(s["order"]) >= 2)
    pair = sorted(first_two.most_common(1)[0][0], key=lambda c: features.index(c)) if first_two else features[:2]
    if verbose:
        m, b = spread["TOE"], binary_report(cm_bagged)
        print(f"    TOE {b['TOE']:.3f} (single resamples {m['low']:.3f} .. {m['high']:.3f}), kappa {b['kappa']:.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    return {
        "target": target, "features": features, "model": model_name, "params": params, "fs_model": fs_model,
        "feature_selection": feature_selection, "n_resamples": n_resamples, "others_ratio": others_ratio,
        "n_others": n_others, "threshold": threshold, "seed": seed,
        "n_rows": int(len(y)), "n_events": int(y.sum()),
        "cm": cm_bagged.tolist(), "cm_row_pct": row_percentages(cm_bagged).round(2).tolist(),
        "bagged": binary_report(cm_bagged), "resample_spread": spread,
        "selections": selections,
        "boundary_pair": pair, "boundary_pair_count": int(first_two.most_common(1)[0][1]) if first_two else 0,
        "oof": pd.DataFrame({"valid_time": df["valid_time"], "block": blocks, "y": y, "p_mean": p_mean}),
        "runtime_s": time.time() - t0,
    }


# ---------------------------------------------------------------------------
# Step 9: decision boundaries in the plane of the two most informative predictors
# ---------------------------------------------------------------------------
def plot_decision_boundaries(df: pd.DataFrame, result: dict, title: str = "", ax=None, grid_size: int | None = None,
                             max_others_shown: int = 3000, seed: int = 0):
    """Out-of-fold observations in the plane of ``result['boundary_pair']`` and the ten fold-specific
    P = threshold boundaries, each fitted on its own training rows (one "others" draw) with only these two
    predictors. No full-data refit is used, so the plot does not leak the validation blocks.
    The grid is coarser for Kumo (every grid point is a query row of the foundation model).
    """
    import matplotlib.pyplot as plt

    if grid_size is None:
        grid_size = 50 if result["model"] == "kumo" else 120
    a, b = result["boundary_pair"]
    df = df.sort_values("valid_time").reset_index(drop=True)
    y, blocks = df[result["target"]].to_numpy(dtype=int), df["block"].to_numpy()
    X = df[[a, b]]
    resampling = {"others_ratio": result["others_ratio"], "n_others": result["n_others"]}
    ok = X.notna().all(axis=1).to_numpy()
    lo_a, hi_a = np.nanpercentile(X[a], [0.5, 99.5])
    lo_b, hi_b = np.nanpercentile(X[b], [0.5, 99.5])
    ga, gb = np.meshgrid(np.linspace(lo_a, hi_a, grid_size), np.linspace(lo_b, hi_b, grid_size))
    grid = pd.DataFrame({a: ga.ravel(), b: gb.ravel()})

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    rng = np.random.default_rng(seed)
    others = np.flatnonzero((y == 0) & ok)
    shown = rng.choice(others, size=min(max_others_shown, len(others)), replace=False)
    ax.scatter(X[a].iloc[shown], X[b].iloc[shown], s=4, c="0.7", alpha=0.5, label=f"other ({len(others)}, "
               f"{len(shown)} shown)")
    events = np.flatnonzero((y == 1) & ok)
    ax.scatter(X[a].iloc[events], X[b].iloc[events], s=10, c="tab:red", alpha=0.8, label=f"event ({len(events)})")

    for i, k in enumerate(np.unique(blocks)):
        tr = np.flatnonzero((blocks != k) & ok)
        tr = tr[resample_training(y[tr], _seed(seed, k, 9), **resampling)]
        p = fit_predict(result["model"], result["params"], X.iloc[tr], y[tr], grid, seed)
        ax.contour(ga, gb, p.reshape(ga.shape), levels=[result["threshold"]], colors="k", linewidths=0.8,
                   alpha=0.6)
    ax.plot([], [], "k-", lw=0.8, label="fold boundaries (P = %.1f)" % result["threshold"])
    ax.set_xlim(lo_a, hi_a)
    ax.set_ylim(lo_b, hi_b)
    ax.set_xlabel(a)
    ax.set_ylabel(b)
    ax.set_title(f"{title}\n{result['model']}: TOE {result['bagged']['TOE']:.3f}; pair chosen first in "
                 f"{result['boundary_pair_count']}/10 folds", fontsize=10)
    ax.legend(loc="best", fontsize=8)
    return ax
