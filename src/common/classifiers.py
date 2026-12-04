"""Binary classifiers for the Phase-1 one-versus-others models (Planning.md Section 1.3 step 5).

Every model is created fresh by ``make_model(name)`` and has the same interface:
``fit(X: DataFrame, y: array)`` and ``predict_proba(X) -> P(event)`` (1-D array).
Imputation and scaling are part of the model, so they are always fitted on the training rows only.

| name       | model                                                              | missing values      |
|------------|--------------------------------------------------------------------|---------------------|
| `linear`   | L2-regularised logistic regression on z-scores (interpretable baseline) | median imputation |
| `knn`      | k-nearest neighbours on z-scores (as in Phase 0), P = share of event votes | median imputation |
| `lightgbm` | gradient-boosted trees (LightGBM)                                  | native              |
| `kumo`     | NVIDIA Kumo-Tabular, pretrained in-context learner (no training)  | native              |
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MODEL_NAMES = ("linear", "knn", "lightgbm", "kumo")

DEFAULT_PARAMS = {
    "linear": {"C": 1.0},
    "knn": {"n_neighbors": 15},
    "lightgbm": {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 10,
                 "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8},
    "kumo": {"size": "large", "num_estimators": 8},
}


class SklearnBinary:
    """Wraps a scikit-learn estimator: DataFrame in, P(event) out."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y):
        self.estimator.fit(X.to_numpy(dtype=float), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.estimator.predict_proba(X.to_numpy(dtype=float))
        classes = list(self.estimator.classes_)
        return proba[:, classes.index(1)] if 1 in classes else np.zeros(len(X))


class CappedKNN:
    """KNN whose k is capped at the number of training rows (small training sets of rare events)."""

    def __init__(self, n_neighbors: int):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        from sklearn.impute import SimpleImputer
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        k = max(1, min(self.n_neighbors, len(y)))
        self.pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier(k))
        self.pipe.fit(X, y)
        self.classes_ = self.pipe.classes_
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)


_KUMO_CACHE: dict = {}


def _kumo_estimator(size: str, device: str):
    """Load the pretrained estimator once per process (loading takes ~20 s, the weights ~855 MB)."""
    key = (size, device)
    if key not in _KUMO_CACHE:
        import sdm

        _KUMO_CACHE[key] = sdm.models.KumoTabular(task="classification", size=size, pretrained=True,
                                                  device=device).eval()
    return _KUMO_CACHE[key]


class KumoBinary:
    """NVIDIA Kumo-Tabular as a classifier: the training rows are the in-context examples.

    Needs ``torch`` and NVIDIA's ``sdm`` package (see README). Uses Kumo's default recipe
    (its own preprocessing) and averages ``num_estimators`` estimators.
    """

    def __init__(self, size: str = "large", num_estimators: int = 8, device: str | None = None, seed: int = 0):
        self.size, self.num_estimators, self.seed = size, num_estimators, seed
        self.device = device

    def fit(self, X: pd.DataFrame, y):
        import sdm
        import torch

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.columns = list(X.columns)
        Xc = X.astype(float).reset_index(drop=True)
        self.stypes = {c: sdm.Stype.numerical for c in self.columns}
        yc = pd.DataFrame({"y": pd.Series(np.asarray(y, dtype=int)).astype(str)})
        self.est = _kumo_estimator(self.size, self.device)
        self.est.fit(
            sdm.TableTensor.from_pandas(df=Xc, stypes=self.stypes).to(self.device),
            sdm.TableTensor.from_pandas(df=yc, stypes={"y": "categorical"}).to(self.device),
            num_estimators=self.num_estimators,
            generator=torch.Generator(self.device).manual_seed(self.seed),
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        import sdm

        Xq = X[self.columns].astype(float).reset_index(drop=True)
        out = self.est.predict(sdm.TableTensor.from_pandas(df=Xq, stypes=self.stypes).to(self.device)).to_pandas()
        return out["1"].to_numpy(dtype=float) if "1" in out.columns else np.zeros(len(X))


def make_model(name: str, params: dict | None = None, seed: int = 0):
    """A new, unfitted model. ``params`` override ``DEFAULT_PARAMS[name]``."""
    p = {**DEFAULT_PARAMS[name], **(params or {})}
    if name == "linear":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return SklearnBinary(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                           LogisticRegression(C=p["C"], max_iter=2000)))
    if name == "knn":
        return SklearnBinary(CappedKNN(p["n_neighbors"]))
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return SklearnBinary(LGBMClassifier(**p, random_state=seed, n_jobs=1, verbose=-1))
    if name == "kumo":
        return KumoBinary(size=p["size"], num_estimators=p["num_estimators"], device=p.get("device"), seed=seed)
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")
