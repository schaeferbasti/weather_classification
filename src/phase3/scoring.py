"""Scoring stage of Phase 3: inner and outer scores of every candidate configuration.

A *configuration* of a recipe is one way to choose the predictors and hyperparameters:

| Recipe            | Configurations                                          |
|-------------------|---------------------------------------------------------|
| ``p1_all``/``p2_all``   | one: all predictors of the set, default hyperparameters |
| ``p1_sfs``/``p2_sfs``/``pool_sfs`` | one: the SFS subset of each part           |
| ``pool_<ranker>`` | one per ``k`` in ``K_GRID``: the top ``k`` of each part's ranking |
| ``p1_tuning``     | default + ``N_TUNING`` TabArena random configurations (SVM: 3 x 3 grid) |

For each configuration one parquet file holds ``row`` (position in the dataset), ``part`` (0 = outer test block,
else the inner validation block) and ``score``; a JSON file next to it holds the configuration and the predictors
used in every part. All choices (threshold, k, hyperparameters, classifier) are made later from these files
(``collect.py``), so no model is ever refitted to make a choice.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase3.models import make_classifier, tuning_configs
from src.phase3.nested import OUTER, nested_scores
from src.phase3.selection import load_selection
from src.phase3.settings import (K_GRID, N_RESAMPLES, N_TUNING, SEED, TARGET, TUNING_RECIPE, predictor_set,
                                 recipe_features)


def configurations(recipe: str, classifier: str) -> list[dict]:
    """Candidate configurations of a recipe: ``{"id", "k", "hyperparameters"}`` (k = None: all / SFS subset)."""
    set_name, method = recipe_features(recipe)
    if recipe == TUNING_RECIPE:
        return [{"id": f"hp{i:02d}", "k": None, "hyperparameters": hp}
                for i, hp in enumerate(tuning_configs(classifier, N_TUNING))]
    if method in ("all", "sfs"):
        return [{"id": "default", "k": None, "hyperparameters": {}}]
    return [{"id": f"k{k:02d}", "k": k, "hyperparameters": {}} for k in K_GRID]


def score_path(out_dir: Path, event: str, classifier: str, recipe: str, outer_block: int, config_id: str) -> Path:
    return Path(out_dir) / "scores" / event / classifier / recipe / f"outer{outer_block:02d}_{config_id}.parquet"


def part_features(out_dir: Path, event: str, outer_block: int, recipe: str, k: int | None) -> dict[int, list[str]]:
    """Predictors of every part (0 = outer fit, j = inner fit without block j)."""
    set_name, method = recipe_features(recipe)
    if method == "all":
        return {OUTER: predictor_set(set_name, event)} | {b: predictor_set(set_name, event) for b in range(1, 11)}
    selection = load_selection(out_dir, event, outer_block, method, set_name)
    key = "selected" if method == "sfs" else "order"
    return {int(part): (out[key] if k is None else out[key][:k]) for part, out in selection["parts"].items()}


def run_scoring(df: pd.DataFrame, event: str, classifier: str, outer_block: int, recipe: str, out_dir: Path,
                config_slice: slice = slice(None), n_resamples: int = N_RESAMPLES, num_cpus: int = 1,
                num_gpus: int = 0, overwrite: bool = False) -> list[Path]:
    target = TARGET[event]
    done = []
    for config in configurations(recipe, classifier)[config_slice]:
        path = score_path(out_dir, event, classifier, recipe, outer_block, config["id"])
        if path.exists() and not overwrite:
            print(f"exists: {path}")
            done.append(path)
            continue
        t0 = time.time()
        features = part_features(out_dir, event, outer_block, recipe, config["k"])

        context = {"df": df, "event": event, "out_dir": out_dir}  # used only by the time-series models

        def make_model(seed, hp=config["hyperparameters"], context=context):
            return make_classifier(classifier, hp, seed=seed, num_cpus=num_cpus, num_gpus=num_gpus, context=context)

        result = nested_scores(df, target, outer_block, make_model, features.__getitem__, n_resamples,
                               seed=SEED)
        inner_parts = df["block"].to_numpy()[result["inner_rows"]]
        frame = pd.DataFrame({
            "row": np.concatenate([result["outer_rows"], result["inner_rows"]]).astype(np.int32),
            "part": np.concatenate([np.full(len(result["outer_rows"]), OUTER), inner_parts]).astype(np.int8),
            "score": np.concatenate([result["outer_scores"], result["inner_scores"]]),
        })
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"event": event, "classifier": classifier, "recipe": recipe, "outer_block": outer_block,
                "config": config, "n_resamples": n_resamples, "features": {str(p): f for p, f in features.items()},
                "seconds": round(time.time() - t0, 1)}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
        tmp = path.with_suffix(".tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(path)  # the parquet is written last and atomically: it marks the configuration as done
        print(f"  {event} {classifier} outer {outer_block} {recipe}/{config['id']}: {meta['seconds']} s", flush=True)
        done.append(path)
    return done
