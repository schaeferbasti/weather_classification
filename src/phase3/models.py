"""Phase-3 classifiers: TabArena's model implementations where they exist, scikit-learn for the SVM.

| Name       | Implementation                                              | Score            |
|------------|-------------------------------------------------------------|------------------|
| `linear`   | AutoGluon ``LinearModel`` (TabArena "LinearModel")           | P(event)         |
| `knn`      | TabArena ``KNNNewModel``                                     | P(event)         |
| `lightgbm` | AutoGluon ``LGBModel`` (TabArena "LightGBM")                 | P(event)         |
| `realmlp`  | TabArena ``RealMLPModel`` (pytabkit)                         | P(event)         |
| `kumo`     | TabArena ``KumoTabularModel`` (NVIDIA ``sdm``, large, GPU)   | P(event)         |
| `svm`      | scikit-learn ``SVC`` (RBF kernel), median imputation, scaling | decision value   |

The time-series models ``minirocket``, ``knn_dtw``, ``moment``, ``mantis`` (windows of past hours) are in
``ts_models.py``; ``make_classifier`` creates them too (``ALL_MODELS``).

Default hyperparameters are TabArena's default configurations (``manual_configs=[{}]``, i.e. the library defaults),
the tuning grids (P3-Tuning) are random configurations from TabArena's search spaces, see ``tuning_configs``.

**Early stopping.** TabArena fits these models as 8-fold bags, each fold model early-stopping on its held-out fold.
Here every fit is already one of 20 resampled draws that are averaged, so a model that needs validation data
(LightGBM always, RealMLP only for configurations with ``use_early_stopping``) holds out a stratified 1/8 of its
training rows instead (one bag fold). The other models use all rows.

All heavy imports are inside the functions, so this module can be imported without TabArena installed.
"""
from __future__ import annotations

import tempfile

import numpy as np
import pandas as pd

from src.phase3.ts_models import TS_DEFAULT_THRESHOLD, TS_MODELS

MODEL_NAMES = ("linear", "knn", "lightgbm", "realmlp", "kumo", "svm")  # tabular models (run 20261210_p3)
ALL_MODELS = MODEL_NAMES + TS_MODELS  # + time-series models on windows of past hours (ts_models.py)
PROBABILISTIC = {"linear", "knn", "lightgbm", "realmlp", "kumo"}  # svm scores are decision values
DEFAULT_THRESHOLD = {name: 0.5 for name in PROBABILISTIC} | {"svm": 0.0} | TS_DEFAULT_THRESHOLD
VAL_FRACTION = 1 / 8
EVAL_METRIC = "roc_auc"  # TabArena's metric for binary tasks (early stopping, RealMLP's validation metric)


def _model_class(name: str):
    if name == "linear":
        from autogluon.tabular.models import LinearModel
        return LinearModel
    if name == "knn":
        from tabarena.models.knn.model import KNNNewModel
        return KNNNewModel
    if name == "lightgbm":
        from autogluon.tabular.models import LGBModel
        return LGBModel
    if name == "realmlp":
        from tabarena.models.realmlp.model import RealMLPModel
        return RealMLPModel
    if name == "kumo":
        from tabarena.models.kumo_tabular.model import KumoTabularModel
        return KumoTabularModel
    raise ValueError(f"No TabArena model for {name!r}")


def _needs_validation(name: str, hyperparameters: dict) -> bool:
    return name == "lightgbm" or (name == "realmlp" and bool(hyperparameters.get("use_early_stopping", False)))


class TabArenaBinary:
    """One TabArena / AutoGluon model: ``fit(X, y)`` on a DataFrame and 0/1 labels, ``score(X)`` = P(event)."""

    def __init__(self, name: str, hyperparameters: dict | None = None, seed: int = 0, num_cpus: int = 1,
                 num_gpus: int = 0):
        self.name, self.hyperparameters, self.seed = name, dict(hyperparameters or {}), seed
        self.num_cpus, self.num_gpus = num_cpus, num_gpus

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        X = X.astype(float).reset_index(drop=True)
        y = pd.Series(np.asarray(y, dtype=int))
        hyperparameters = dict(self.hyperparameters)
        if self.name == "knn" and "n_neighbors" in hyperparameters:  # search space reaches 500, HWE fits have ~100 rows
            hyperparameters["n_neighbors"] = int(min(hyperparameters["n_neighbors"], len(y) - 1))
        fit_kwargs = {}
        if _needs_validation(self.name, self.hyperparameters):
            from sklearn.model_selection import train_test_split
            train, val = train_test_split(np.arange(len(y)), test_size=VAL_FRACTION, stratify=y, random_state=self.seed)
            fit_kwargs = {"X_val": X.iloc[val].reset_index(drop=True), "y_val": y.iloc[val].reset_index(drop=True)}
            X, y = X.iloc[train].reset_index(drop=True), y.iloc[train].reset_index(drop=True)
        self._tmp = tempfile.TemporaryDirectory(prefix=f"p3_{self.name}_")
        self.model = _model_class(self.name)(path=self._tmp.name, name=self.name, problem_type="binary",
                                             eval_metric=EVAL_METRIC, hyperparameters=hyperparameters)
        self.model.fit(X=X, y=y, num_cpus=self.num_cpus, num_gpus=self.num_gpus, random_seed=self.seed,
                       verbosity=0, **fit_kwargs)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        proba = np.asarray(self.model.predict_proba(X.astype(float).reset_index(drop=True)), dtype=float)
        return proba[:, 1] if proba.ndim == 2 else proba  # AutoGluon returns P(class 1) for binary tasks


class SVMBinary:
    """scikit-learn SVC with an RBF kernel; ``score`` is the decision value (> 0 = event side)."""

    def __init__(self, hyperparameters: dict | None = None, seed: int = 0):
        self.hyperparameters, self.seed = {"C": 1.0, "gamma": "scale", **(hyperparameters or {})}, seed

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        self.pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  SVC(kernel="rbf", random_state=self.seed, **self.hyperparameters))
        self.pipe.fit(X.to_numpy(dtype=float), np.asarray(y, dtype=int))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe.decision_function(X.to_numpy(dtype=float))


def make_classifier(name: str, hyperparameters: dict | None = None, seed: int = 0, num_cpus: int = 1,
                    num_gpus: int = 0, context: dict | None = None):
    """A new, unfitted classifier. Time-series models need ``context`` (whole dataset, event, run folder)."""
    if name in TS_MODELS:
        if hyperparameters:
            raise ValueError(f"{name}: no hyperparameter tuning (defaults only)")
        from src.phase3.ts_models import make_ts_classifier
        return make_ts_classifier(name, seed, num_cpus, context)
    if name == "svm":
        return SVMBinary(hyperparameters, seed)
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown classifier {name!r}; choose from {ALL_MODELS}")
    return TabArenaBinary(name, hyperparameters, seed, num_cpus, num_gpus)


# ---------------------------------------------------------------------------------------------------------
# P3-Tuning: hyperparameter configurations (the first one is always the default)
# ---------------------------------------------------------------------------------------------------------
SVM_GRID = [{"C": c, "gamma": g} for c in (0.1, 1.0, 10.0) for g in ("scale", 0.01, 0.1)]


def tuning_configs(name: str, n_random: int, seed: int = 1234) -> list[dict]:
    """Default configuration + ``n_random`` random configurations of TabArena's search space for ``name``.

    The SVM uses a fixed 3 x 3 grid of C and gamma (its default C=1, gamma="scale" first). Kumo-Tabular has no
    search space in TabArena (only its default).
    """
    if name == "svm":
        default = {"C": 1.0, "gamma": "scale"}
        return [default] + [c for c in SVM_GRID if c != default]
    if name == "kumo":
        return [{}]
    if name == "lightgbm":
        from tabarena.models.lightgbm.hpo import generate_configs_lightgbm
        configs = generate_configs_lightgbm(num_random_configs=n_random)
    elif name == "realmlp":
        from tabarena.models.realmlp.hpo import generate_configs_realmlp
        configs = generate_configs_realmlp(num_random_configs=n_random, seed=seed)
    else:
        from autogluon.common.space import Space

        from tabarena.models.knn.hpo import search_space as knn_space
        from tabarena.models.lr.hpo import search_space as lr_space

        space = {"knn": knn_space, "linear": lr_space}[name]
        rng = np.random.default_rng(seed)
        configs = [{key: (_sample(value, rng) if isinstance(value, Space) else value) for key, value in space.items()}
                   for _ in range(n_random)]
    return [{}] + [dict(c) for c in configs]


def _sample(space, rng: np.random.Generator):
    """One random value of an AutoGluon search-space entry (Categorical or Real)."""
    from autogluon.common.space import Categorical, Real

    if isinstance(space, Categorical):
        return space.data[int(rng.integers(len(space.data)))]
    if isinstance(space, Real):
        if space.log:
            return float(np.exp(rng.uniform(np.log(space.lower), np.log(space.upper))))
        return float(rng.uniform(space.lower, space.upper))
    raise TypeError(f"Unsupported search space {space!r}")
