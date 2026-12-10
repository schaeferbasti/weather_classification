"""Selection stage of Phase 3: predictor subsets (SFS) and rankings (SelectArena) per part of the nested CV.

A *part* is the training rows of one fit: part 0 = the 9 training blocks of outer block ``k`` (outer fit),
part ``j`` = those 9 blocks without inner block ``j`` (inner fit). Selection on a part only sees that part's rows,
so the inner scores of a selection recipe are honest estimates for the choice of ``k`` (number of predictors).

* **SFS:** greedy forward selection minimising the pooled TOE of a leave-one-block-out CV inside the part, exactly
  the Phase-1 rule (``src.common.binary_experiment.forward_selection``: one 1:1 draw per inner split, threshold
  0.5, at least 2 predictors, the subset with the lowest inner TOE). The proxy is always TabArena's LightGBM
  (default configuration), whatever the final classifier.
* **Rankers:** SelectArena's F-test, LightGBM gain, LassoNet and CD-PFN score every predictor; the ranking is the
  mean rank over ``N_RANK_DRAWS`` 1:1 draws of the part's rows (the data the classifiers are trained on).

One selection task = (event, outer block, method, predictor set) and computes all 10 parts; the result is one JSON
file. The selection depends neither on the final classifier nor on its hyperparameters, so it is computed once and
shared by all scoring tasks.
"""
from __future__ import annotations

import importlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.binary_experiment import resample_training
from src.phase3.models import make_classifier
from src.phase3.nested import OUTER, toe
from src.phase3.settings import BLOCKS, N_RANK_DRAWS, RANKER_CLASSES, SEED, SFS_MIN_FEATURES, TARGET, predictor_set

PROXY = "lightgbm"


def parts(outer_block: int) -> list[int]:
    """Part 0 (outer fit) and the 9 inner blocks."""
    return [OUTER] + [b for b in BLOCKS if b != outer_block]


def part_rows(blocks: np.ndarray, outer_block: int, part: int) -> np.ndarray:
    keep = blocks != outer_block
    if part != OUTER:
        keep &= blocks != part
    return np.flatnonzero(keep)


def _rng(*keys) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(k) for k in keys]))


def forward_selection(X: pd.DataFrame, y: np.ndarray, blocks: np.ndarray, features: list[str], seed: int,
                      threshold: float = 0.5, min_features: int = SFS_MIN_FEATURES, num_cpus: int = 1) -> dict:
    """Phase-1 forward selection with the TabArena LightGBM proxy (same rule as the Phase-1 function)."""
    splits = []
    for b in np.unique(blocks):
        tr, va = np.flatnonzero(blocks != b), np.flatnonzero(blocks == b)
        splits.append((tr[resample_training(y[tr], _rng(seed, b))], va))

    def inner_toe(cols: list[str]) -> float:
        pred = np.zeros(len(y), dtype=bool)
        for tr, va in splits:
            model = make_classifier(PROXY, seed=seed, num_cpus=num_cpus).fit(X.iloc[tr][cols], y[tr])
            pred[va] = model.score(X.iloc[va][cols]) >= threshold
        return toe(y, pred)

    order, scores, remaining = [], [], list(features)
    while remaining:
        trial = {c: inner_toe(order + [c]) for c in remaining}
        best = min(remaining, key=lambda c: trial[c])  # ties: earlier feature in ``features``
        if scores and trial[best] >= scores[-1] and len(order) >= min_features:
            break
        order.append(best)
        scores.append(trial[best])
        remaining.remove(best)
    best_len = max(int(np.argmin(scores)) + 1, 1)
    return {"order": order, "scores": scores, "selected": order[:best_len]}


def rank_features(X: pd.DataFrame, y: np.ndarray, method: str, seed: int, n_draws: int = N_RANK_DRAWS) -> dict:
    """Ranking (best first) by the mean rank over ``n_draws`` 1:1 draws, and the mean scores."""
    from selectarena.methods.registry import NAME_TO_MODULE_MAP

    name = RANKER_CLASSES[method]
    cls = getattr(importlib.import_module("selectarena.methods." + NAME_TO_MODULE_MAP[name]), name)
    ranks, scores = [], []
    for draw in range(n_draws):
        rows = resample_training(y, _rng(seed, draw, 23))
        selector = cls(max_features=X.shape[1] - 1, random_state=seed + draw, verbosity=0)
        selector.fit_transform(X.iloc[rows].reset_index(drop=True), pd.Series(y[rows]), problem_type="binary",
                               eval_metric="roc_auc")
        s = pd.Series(selector._feature_scores, dtype=float).reindex(X.columns).fillna(-np.inf)
        scores.append(s)
        ranks.append(s.rank(ascending=False, method="first"))
    mean_rank = pd.concat(ranks, axis=1).mean(axis=1)
    order = list(mean_rank.sort_values(kind="stable").index)  # ties: order of X.columns
    return {"order": order, "mean_rank": mean_rank.loc[order].round(3).tolist(),
            "mean_score": pd.concat(scores, axis=1).replace(-np.inf, np.nan).mean(axis=1).loc[order].tolist()}


def selection_path(out_dir: Path, event: str, outer_block: int, method: str, set_name: str) -> Path:
    return Path(out_dir) / "selection" / event / f"{set_name}_{method}_outer{outer_block:02d}.json"


def run_selection(df: pd.DataFrame, event: str, outer_block: int, method: str, set_name: str, out_dir: Path,
                  num_cpus: int = 1, overwrite: bool = False) -> Path:
    """All 10 parts of one (event, outer block, method, set); skipped if the file exists."""
    path = selection_path(out_dir, event, outer_block, method, set_name)
    if path.exists() and not overwrite:
        print(f"exists: {path}")
        return path
    features = predictor_set(set_name, event)
    y_all = df[TARGET[event]].to_numpy(dtype=int)
    blocks = df["block"].to_numpy()
    result = {"event": event, "outer_block": outer_block, "method": method, "set": set_name, "features": features,
              "proxy": PROXY if method == "sfs" else None, "parts": {}}
    for part in parts(outer_block):
        t0 = time.time()
        rows = part_rows(blocks, outer_block, part)
        X, y = df[features].iloc[rows].reset_index(drop=True), y_all[rows]
        seed = SEED + 1000 * outer_block + part
        if method == "sfs":
            out = forward_selection(X, y, blocks[rows], features, seed=seed, num_cpus=num_cpus)
        else:
            out = rank_features(X, y, method, seed=seed)
        out["seconds"] = round(time.time() - t0, 1)
        result["parts"][str(part)] = out
        print(f"  {event} outer {outer_block} {set_name}/{method} part {part}: {out['order'][:6]}"
              f"{' -> ' + str(out['selected']) if 'selected' in out else ''} ({out['seconds']} s)", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(path)  # atomic: a half-written file never looks finished
    return path


def load_selection(out_dir: Path, event: str, outer_block: int, method: str, set_name: str) -> dict:
    path = selection_path(out_dir, event, outer_block, method, set_name)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run the selection stage first")
    return json.loads(path.read_text())
