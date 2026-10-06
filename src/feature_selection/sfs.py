import time

import numpy as np
import pandas as pd

from src.feature_selection.fs_utils import timed_out
from src.model_eval.eval_utils import evaluate_other_proxy_model


def sfs(X: pd.DataFrame, y: pd.Series, time_limit: int, max_features: int, random_state: int):
    start_time = time.monotonic()
    current_features = []
    values = []  # marginal proxy-score gain when each feature was added (its "value")
    prev_score = 0.0
    available_features = list(X.columns)

    if max_features >= len(available_features):  # trivial case
        return [{"feature": str(f), "value": float("nan")} for f in available_features]

    while len(current_features) < max_features and available_features:
        if timed_out(time_limit, start_time):
            break

        best_score = -np.inf
        best_feature = None

        for feature in available_features:
            if timed_out(time_limit, start_time):
                break

            time_to_fit = None
            if time_limit is not None:
                remaining = time_limit - (time.monotonic() - start_time)
                time_to_fit = max(0.0, remaining * 0.9)

            test_X = X[[*current_features, feature]]
            score = evaluate_other_proxy_model(X=test_X, y=y, time_limit=time_to_fit, random_state=random_state)
            del test_X

            if score is None:
                continue

            if score > best_score:
                best_score = score
                best_feature = feature

        if best_feature is None:
            break

        current_features.append(best_feature)
        available_features.remove(best_feature)
        values.append(best_score - prev_score)  # marginal gain from adding this feature
        prev_score = best_score
    return [
        {"feature": str(f), "value": float(v)}
        for f, v in zip(current_features, values)
    ]
