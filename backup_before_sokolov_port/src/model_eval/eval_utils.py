import tempfile

import numpy as np
from sklearn import metrics
import pandas as pd
from autogluon.core.data import LabelCleaner
from autogluon.core.utils import generate_train_test_split
from autogluon.features import AutoMLPipelineFeatureGenerator
from sklearn.metrics import zero_one_loss, recall_score
from sklearn.neighbors import KNeighborsClassifier


"""def evaluate_autogluon_proxy_model(
        X: pd.DataFrame,
        y: pd.Series,
        time_limit: int | None = None,
        n_train_subsample: int | None = 10_000,
        n_val_fraction: float = 0.33,
) -> float | None:
    from autogluon.core.models import BaggedEnsembleModel
    from autogluon.core.utils.utils import generate_train_test_split
    from autogluon.features.generators import AutoMLPipelineFeatureGenerator
    from autogluon.core.utils.exceptions import NoValidFeatures

    if self.proxy_mode_config is None:
        raise ValueError(
            "Proxy mode is not configured but the feature selection method needs a proxy model. "
            "Pass a ProxyModelConfig to the feature selection method!"
        )
    assert self.proxy_mode_config.eval_metric is not None, "When ProxyModel is needed, eval_metric must be set."
    assert self.proxy_mode_config.problem_type is not None, "When ProxyModel is needed, problem_type must be set."
    self._log(20, f"\tFitting Proxy Model (remaining time_limit: {time_limit})")

    # Init Proxy model
    problem_type = self.proxy_mode_config.problem_type
    eval_metric = self.proxy_mode_config.eval_metric
    model_class = self.proxy_mode_config.model_class
    use_bagged_model = self.proxy_mode_config.use_bagged_model
    hps = self.proxy_mode_config.model_hyperparameters
    bagging_hps = self.proxy_mode_config.bagging_hyperparameters
    verbosity = self.proxy_mode_config.verbosity
    model_kwargs = dict(
        name=f"ProxyModel_{model_class.ag_name}",
        problem_type=problem_type,
        eval_metric=eval_metric,
        hyperparameters=hps,
    )

    # Validation splits + Subsampling
    X, y = X.copy(), y.copy()  # avoid modifying the input data
    X_train, X_val, y_train, y_val = generate_train_test_split(
        X=X, y=y, test_size=n_val_fraction, random_state=self.random_state, problem_type=problem_type
    )
    del X, y  # free up memory
    if (n_train_subsample is not None) and (len(X_train) > n_train_subsample):
        self._log(
            20,
            f"\tNumber of training samples {len(X_train)} is greater than {n_train_subsample}. "
            f"Using {n_train_subsample} samples as training data.",
        )
        drop_ratio = 1.0 - n_train_subsample / len(X_train)
        X_train, _, y_train, _ = generate_train_test_split(
            X=X_train, y=y_train, problem_type=problem_type, random_state=self.random_state, test_size=drop_ratio
        )

    # Preprocessing
    feature_generator, label_cleaner = (
        AutoMLPipelineFeatureGenerator(verbosity=verbosity),
        LabelCleaner.construct(problem_type=problem_type, y=y_train, verbose=verbosity > 1),
    )
    X_train, y_train = (
        feature_generator.fit_transform(X_train),
        label_cleaner.transform(y_train),
    )
    X_val, y_val = feature_generator.transform(X_val), label_cleaner.transform(y_val)

    # Run proxy model
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_kwargs["path"] = tmp_dir
            if use_bagged_model:
                model = BaggedEnsembleModel(
                    model_class(**model_kwargs),
                    hyperparameters=bagging_hps,
                )
            else:
                model = model_class(**model_kwargs)
            model.rename("FeatureSelector_" + model.name)
            model.fit(
                X=X_train,
                y=y_train,
                time_limit=time_limit,
                num_classes=label_cleaner.num_classes,
                label_cleaner=label_cleaner,
            )
            score = model.score(X=X_val, y=y_val)
    except NoValidFeatures:
        self._log(
            30,
            "Proxy model received no valid features (all dropped as constant after split). "
            "Returning None.",
        )
        return None
    # Ensure Python dtype
    return float(score)"""


def evaluate_other_proxy_model(
        X: pd.DataFrame,
        y: pd.Series,
        time_limit: int | None = None,
        random_state: int = 42,
        n_train_subsample: int | None = 10_000,
        n_val_fraction: float = 0.33,
) -> float | None:
    problem_type = "multiclass"  # "binary", "multiclass", "regression"
    verbosity: int = 0

    X, y = X.copy(), y.copy()  # avoid modifying the input data
    X_train, X_val, y_train, y_val = generate_train_test_split(
        X=X, y=y, test_size=n_val_fraction, random_state=random_state, problem_type=problem_type
    )
    del X, y  # free up memory
    if (n_train_subsample is not None) and (len(X_train) > n_train_subsample):
        drop_ratio = 1.0 - n_train_subsample / len(X_train)
        X_train, _, y_train, _ = generate_train_test_split(
            X=X_train, y=y_train, problem_type=problem_type, random_state=random_state, test_size=drop_ratio
        )

    # Preprocessing
    feature_generator, label_cleaner = (
        AutoMLPipelineFeatureGenerator(verbosity=verbosity),
        LabelCleaner.construct(problem_type=problem_type, y=y_train, verbose=verbosity > 1),
    )
    X_train, y_train = (
        feature_generator.fit_transform(X_train),
        label_cleaner.transform(y_train),
    )
    X_val, y_val = feature_generator.transform(X_val), label_cleaner.transform(y_val)

    clf = KNeighborsClassifier(n_neighbors=49)
    clf.fit(X_train, y_train)
    clf.predict(X_val)
    y_pred = clf.predict(X_val)

    total_omission_error = 1.0 - recall_score(
        y_true=y_val,
        y_pred=y_pred,
        average="macro",
        zero_division=0,
    )

    total_omission_error = calc_total_omission_error(y_val, y_pred)
    return float(total_omission_error)


def calc_total_omission_error(y_true, y_pred):
    """ N is number of samples, K is number of classes, i is the index of the sample, 
    j and k are the indices of classes, y are the reference (known) class names, 
    and ^y are the predicted class names"""
    classes = np.unique(
        np.concatenate([
            np.asarray(y_true),
            np.asarray(y_pred),
        ])
    )
    confusion_matrix = metrics.confusion_matrix(y_true, y_pred, labels=classes)
    support = confusion_matrix.sum(axis=1)
    true_positives = np.diag(confusion_matrix)
    false_negatives = support - true_positives
    valid = support > 0
    omission_error_per_class = (
            false_negatives[valid] / support[valid]
    )
    toe = omission_error_per_class.mean()
    return toe
