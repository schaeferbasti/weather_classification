"""Time-series classifiers of Phase 3: each hour is classified from the window of its past hours (``windows.py``).

They have the same interface as the tabular models (``fit(X, y)``, ``score(X)``), so the nested block CV, the 1:1
resampling, the thresholds and ``collect`` are unchanged. ``X`` is the usual predictor frame of the training or test
rows; these models use only its row index (= position in the dataset) and its columns (the channels) to look up the
windows, which ``context["df"]`` (the whole dataset) provides.

| Name        | Implementation                                                                | Score          |
|-------------|-------------------------------------------------------------------------------|----------------|
| `minirocket`| aeon ``MiniRocket`` transform (10,000 kernels) + scaling + ``RidgeClassifierCV`` (as in the MiniRocket paper) | decision value |
| `knn_dtw`   | aeon ``KNeighborsTimeSeriesClassifier``, DTW distance; 20 neighbours, distance weights (= TabArena KNN defaults) | P(event) |
| `moment`    | frozen MOMENT-1-large embeddings (``embed.py``) + RBF SVM (same as our ``svm``) | decision value |
| `mantis`    | frozen Mantis-8M embeddings (``embed.py``) + RBF SVM (same as our ``svm``)      | decision value |

MiniRocket and KNN-DTW standardise every channel with the training windows' mean / std. No hyperparameter tuning
(defaults only). All heavy imports are inside the methods.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.phase3.windows import ChannelScaler, make_windows

TS_MODELS = ("minirocket", "knn_dtw", "moment", "mantis")
TS_DEFAULT_THRESHOLD = {"minirocket": 0.0, "knn_dtw": 0.5, "moment": 0.0, "mantis": 0.0}
KNN_NEIGHBORS = 20


def _windows(context: dict, X: pd.DataFrame) -> np.ndarray:
    df = context["df"]
    rows = X.index.to_numpy()
    assert rows.min() >= 0 and rows.max() < len(df), "X must keep the dataset positions as its index"
    return make_windows(df, list(X.columns))[rows]


class MiniRocketBinary:
    def __init__(self, seed: int = 0, num_cpus: int = 1, context: dict | None = None):
        self.seed, self.num_cpus, self.context = seed, num_cpus, context

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        from aeon.transformations.collection.convolution_based import MiniRocket
        from sklearn.linear_model import RidgeClassifierCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        windows = _windows(self.context, X)
        self.scaler = ChannelScaler().fit(windows)
        self.rocket = MiniRocket(n_kernels=10_000, n_jobs=self.num_cpus, random_state=self.seed)
        features = self.rocket.fit_transform(self.scaler.transform(windows))
        self.head = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)))
        self.head.fit(features, np.asarray(y, dtype=int))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        features = self.rocket.transform(self.scaler.transform(_windows(self.context, X)))
        return self.head.decision_function(features)


class KNNDTWBinary:
    def __init__(self, seed: int = 0, num_cpus: int = 1, context: dict | None = None):
        self.seed, self.num_cpus, self.context = seed, num_cpus, context

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier

        windows = _windows(self.context, X)
        y = np.asarray(y, dtype=int)
        self.scaler = ChannelScaler().fit(windows)
        self.model = KNeighborsTimeSeriesClassifier(n_neighbors=min(KNN_NEIGHBORS, len(y) - 1), weights="distance",
                                                    distance="dtw", n_jobs=self.num_cpus)
        self.model.fit(self.scaler.transform(windows), y)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.model.predict_proba(self.scaler.transform(_windows(self.context, X)))
        return proba[:, list(self.model.classes_).index(1)]


class EmbeddingSVM:
    """RBF SVM (our ``svm``: median imputation, scaling, C=1, gamma="scale") on frozen foundation-model embeddings."""

    def __init__(self, model: str, seed: int = 0, context: dict | None = None):
        from src.phase3.embed import embedding_path, load_embeddings

        self.model_name, self.seed, self.context = model, seed, context
        self.embedding = load_embeddings(context["out_dir"], model, context["event"])
        self.meta = json.loads(embedding_path(context["out_dir"], model, context["event"]).with_suffix(".json")
                               .read_text())

    def _vectors(self, X: pd.DataFrame) -> pd.DataFrame:
        assert list(X.columns) == self.meta["features"], "embedding was made from other predictors"
        return pd.DataFrame(np.asarray(self.embedding[X.index.to_numpy()]))

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        from src.phase3.models import SVMBinary

        self.svm = SVMBinary(seed=self.seed).fit(self._vectors(X), y)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.svm.score(self._vectors(X))


def make_ts_classifier(name: str, seed: int = 0, num_cpus: int = 1, context: dict | None = None):
    if context is None or "df" not in context:
        raise ValueError(f"{name} needs context={{'df', 'event', 'out_dir'}} (see scoring.run_scoring)")
    if name == "minirocket":
        return MiniRocketBinary(seed, num_cpus, context)
    if name == "knn_dtw":
        return KNNDTWBinary(seed, num_cpus, context)
    if name in ("moment", "mantis"):
        return EmbeddingSVM(name, seed, context)
    raise ValueError(f"Unknown time-series classifier {name!r}; choose from {TS_MODELS}")
