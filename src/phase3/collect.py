"""Collect step of Phase 3: make every choice in the inner loop, evaluate on the outer blocks.

Choice rule (per event, outer block): for every candidate configuration, the threshold with the lowest pooled inner
TOE (``best_threshold``) and that TOE; the candidate with the lowest inner TOE wins (ties: the first in the list,
i.e. the default configuration / the smaller k / the classifier earlier in ``ALL_MODELS``). The outer block is then
predicted with the winner's outer scores and threshold. Baselines use the fixed default threshold instead.

| Experiment                 | Candidates                                                   | Threshold   |
|----------------------------|--------------------------------------------------------------|-------------|
| ``B-P1-all`` ... ``B-P2-SFS`` | the recipe (one configuration)                            | 0.5 (SVM 0) |
| ``P3-Threshold/B-...``     | the same recipe                                              | inner       |
| ``P3-Selection/<method>``  | ``pool_<method>``: the k grid (SFS: one configuration)       | inner       |
| ``P3-Tuning``              | ``p1_tuning`` (Kumo-Tabular has no search space: ``p1_all``) | inner       |
| ``P3-Full``                | every configuration of every recipe and classifier present   | inner       |

Outputs in ``<run>/collect/``: ``summary.csv`` (TOE, ROC AUC, share of true alarms), ``choices.csv`` (per outer
block: chosen configuration, threshold, inner TOE), ``bootstrap.csv`` (paired day bootstrap of TOE against
``B-P1-all`` and ``B-P2-all`` of the same classifier; P3-Full against B-P2-all of every classifier),
``selection_stability.csv`` (how often each predictor is chosen over the 10 outer fits), ``oof.parquet``.

ROC AUC is computed on the pooled outer scores, as in Phases 1-2 (so P3-Threshold has the ROC AUC of its baseline).
P3-Full mixes classifiers (P(event) and SVM decision values), so its ROC AUC uses the *margins* instead (score minus
the threshold of its outer block), which puts all scores on a common scale around their decision boundary.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.common.bootstrap import paired_toe_difference
from src.phase3.models import ALL_MODELS, DEFAULT_THRESHOLD
from src.phase3.nested import OUTER, best_threshold, toe
from src.phase3.settings import BASELINE_RECIPES, BLOCKS, EVENTS, SELECTION_RECIPES, TARGET, TUNING_RECIPE

N_BOOT = 2000


def load_scores(out_dir: Path, extra_runs=()) -> pd.DataFrame:
    """One row per (event, classifier, recipe, config, outer block) with its score frame and features.

    ``extra_runs``: other run folders whose score files are added, for the recipes present in ``out_dir`` only (e.g.
    the tabular models' ``p2_all`` next to the time-series models). All runs use the same seeds, so the training rows
    of every draw are the same and the comparisons stay paired.
    """
    own = sorted((Path(out_dir) / "scores").glob("*/*/*/outer*.parquet"))
    recipes = {path.parent.name for path in own}
    extra = [path for run in extra_runs for path in sorted((Path(run) / "scores").glob("*/*/*/outer*.parquet"))
             if path.parent.name in recipes]
    records = []
    for path in own + extra:
        meta = json.loads(path.with_suffix(".json").read_text())
        records.append({"event": meta["event"], "classifier": meta["classifier"], "recipe": meta["recipe"],
                        "config": meta["config"]["id"], "outer_block": meta["outer_block"],
                        "n_features": len(meta["features"][str(OUTER)]), "features": meta["features"][str(OUTER)],
                        "hyperparameters": meta["config"]["hyperparameters"], "path": path})
    return pd.DataFrame(records)


def complete_candidates(index: pd.DataFrame) -> pd.DataFrame:
    """Keep only (event, classifier, recipe, config) with all 10 outer blocks; report the others."""
    counts = index.groupby(["event", "classifier", "recipe", "config"])["outer_block"].nunique()
    incomplete = counts[counts < len(BLOCKS)]
    if len(incomplete):
        print(f"incomplete (ignored): {len(incomplete)} configurations, e.g.\n{incomplete.head(10)}")
    keep = counts[counts == len(BLOCKS)].index
    return index.set_index(["event", "classifier", "recipe", "config"]).loc[keep].reset_index()


class Candidate:
    """Scores of one configuration in one outer block, and its inner-loop threshold and TOE."""

    def __init__(self, row: pd.Series, y: np.ndarray):
        frame = pd.read_parquet(row["path"])
        self.info = row
        outer, inner = frame[frame["part"] == OUTER], frame[frame["part"] != OUTER]
        self.outer_rows, self.outer_scores = outer["row"].to_numpy(), outer["score"].to_numpy()
        self.threshold, self.inner_toe = best_threshold(y[inner["row"].to_numpy()], inner["score"].to_numpy())
        default = DEFAULT_THRESHOLD[row["classifier"]]
        self.default_threshold = default
        self.inner_toe_default = toe(y[inner["row"].to_numpy()], inner["score"].to_numpy() >= default)


def choose(candidates: list[Candidate]) -> Candidate:
    return min(candidates, key=lambda c: c.inner_toe)  # min keeps the first of equal values


def experiment_candidates(index: pd.DataFrame, event: str, classifier: str | None) -> dict[str, tuple[pd.DataFrame, bool]]:
    """Experiment name -> (candidate rows, use inner threshold)."""
    sub = index[(index["event"] == event) & ((index["classifier"] == classifier) if classifier else True)]
    out = {}
    for recipe, name in BASELINE_RECIPES.items():
        out[name] = (sub[sub["recipe"] == recipe], False)
        out[f"P3-Threshold/{name}"] = (sub[sub["recipe"] == recipe], True)
    for recipe in SELECTION_RECIPES:
        out[f"P3-Selection/{recipe.removeprefix('pool_')}"] = (sub[sub["recipe"] == recipe], True)
    tuning = sub[sub["recipe"] == TUNING_RECIPE]
    out["P3-Tuning"] = (tuning if len(tuning) or classifier != "kumo" else sub[sub["recipe"] == "p1_all"], True)
    return {name: value for name, value in out.items() if len(value[0])}


def evaluate(index: pd.DataFrame, df: pd.DataFrame):
    """Out-of-fold predictions and choices of every experiment."""
    oof, choices = [], []
    cache: dict = {}
    for event in EVENTS:
        y = df[TARGET[event]].to_numpy(dtype=int)
        groups = [(clf, experiment_candidates(index, event, clf)) for clf in ALL_MODELS]
        full = index[index["event"] == event].copy()
        full["order"] = full["classifier"].map({m: i for i, m in enumerate(ALL_MODELS)})
        groups.append(("chosen", {"P3-Full": (full.sort_values("order", kind="stable"), True)}))
        for classifier, experiments in groups:
            for name, (rows, inner_threshold) in experiments.items():
                for outer in BLOCKS:
                    part = rows[rows["outer_block"] == outer]
                    if part.empty:
                        continue
                    cands = []
                    for _, row in part.iterrows():
                        key = row["path"]
                        if key not in cache:
                            cache[key] = Candidate(row, y)
                        cands.append(cache[key])
                    best = choose(cands) if inner_threshold else cands[0]
                    threshold = best.threshold if inner_threshold else best.default_threshold
                    oof.append(pd.DataFrame({
                        "event": event, "classifier": classifier, "experiment": name, "outer_block": outer,
                        "row": best.outer_rows, "y": y[best.outer_rows], "score": best.outer_scores,
                        "margin": best.outer_scores - threshold, "alarm": best.outer_scores >= threshold}))
                    info = best.info
                    choices.append({"event": event, "classifier": classifier, "experiment": name,
                                    "outer_block": outer, "chosen_classifier": info["classifier"],
                                    "recipe": info["recipe"], "config": info["config"], "threshold": threshold,
                                    "inner_TOE": best.inner_toe if inner_threshold else best.inner_toe_default,
                                    "n_candidates": len(cands), "n_features": info["n_features"],
                                    "features": " ".join(info["features"]),
                                    "hyperparameters": json.dumps(info["hyperparameters"], default=str)})
    oof = pd.concat(oof, ignore_index=True)
    oof["valid_time"] = df["valid_time"].to_numpy()[oof["row"].to_numpy()]
    return oof, pd.DataFrame(choices)


def summarise(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (event, classifier, name), g in oof.groupby(["event", "classifier", "experiment"], sort=False):
        if g["outer_block"].nunique() < len(BLOCKS):
            continue
        y, alarm = g["y"].to_numpy(), g["alarm"].to_numpy()
        rows.append({"event": event, "classifier": classifier, "experiment": name, "TOE": toe(y, alarm),
                     "ROC_AUC": roc_auc_score(y, g["margin" if name == "P3-Full" else "score"]), "true_alarm_share": y[alarm].mean() if alarm.any() else np.nan,
                     "n_alarms": int(alarm.sum()), "n_events": int(y.sum())})
    return pd.DataFrame(rows)


def bootstrap(oof: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    rows = []
    keyed = {k: g.sort_values("row") for k, g in oof.groupby(["event", "classifier", "experiment"])}
    for (event, classifier, name), g in keyed.items():
        refs = [(classifier, b) for b in ("B-P1-all", "B-P2-all") if b != name]
        if classifier == "chosen":
            refs = [(c, "B-P2-all") for c in ALL_MODELS]
        for ref_classifier, ref in refs:
            a = keyed.get((event, ref_classifier, ref))
            if a is None or len(a) != len(g) or not np.array_equal(a["row"].to_numpy(), g["row"].to_numpy()):
                continue
            r = paired_toe_difference(g["y"], a["alarm"], g["alarm"], g["valid_time"], n_boot=n_boot, seed=0)
            rows.append({"event": event, "classifier": classifier, "experiment": name,
                         "reference": f"{ref_classifier}/{ref}", "dTOE": r["diff"], "low": r["low"], "high": r["high"],
                         "share_better": r["share_b_better"], "n_days": r["n_days"]})
    return pd.DataFrame(rows)


def selection_stability(out_dir: Path) -> pd.DataFrame:
    """Per event and selection: how often each predictor is in the outer-fit subset (SFS) or top 10 (rankers)."""
    rows = []
    for path in sorted((Path(out_dir) / "selection").glob("*/*.json")):
        sel = json.loads(path.read_text())
        part = sel["parts"][str(OUTER)]
        chosen = part["selected"] if sel["method"] == "sfs" else part["order"][:10]
        for rank, feature in enumerate(chosen, start=1):
            rows.append({"event": sel["event"], "set": sel["set"], "method": sel["method"],
                         "outer_block": sel["outer_block"], "feature": feature, "rank": rank})
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    return (frame.groupby(["event", "set", "method", "feature"])
            .agg(n_outer=("outer_block", "nunique"), mean_rank=("rank", "mean")).reset_index()
            .sort_values(["event", "set", "method", "n_outer", "mean_rank"], ascending=[True, True, True, False, True]))


def run_collect(df: pd.DataFrame, out_dir: Path, n_boot: int = N_BOOT, extra_runs=()) -> Path:
    index = load_scores(out_dir, extra_runs)
    if index.empty:
        raise SystemExit(f"no score files in {out_dir}/scores")
    index = complete_candidates(index)
    oof, choices = evaluate(index, df)
    target = Path(out_dir) / "collect"
    target.mkdir(parents=True, exist_ok=True)
    summary = summarise(oof)
    summary.to_csv(target / "summary.csv", index=False, float_format="%.4f")
    choices.to_csv(target / "choices.csv", index=False, float_format="%.4f")
    bootstrap(oof, n_boot).to_csv(target / "bootstrap.csv", index=False, float_format="%.4f")
    selection_stability(out_dir).to_csv(target / "selection_stability.csv", index=False, float_format="%.2f")
    oof.to_parquet(target / "oof.parquet", index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 500):
        print((summary.assign(TOE=100 * summary["TOE"]).round(3)).to_string(index=False))
    return target

