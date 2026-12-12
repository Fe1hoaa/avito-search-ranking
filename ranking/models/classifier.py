"""Классификатор и ожидаемый вес действия."""

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd

from ranking.features.tabular import CATEGORICAL_FEATURES


def fit_baseline(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    iterations: int,
    threads: int,
) -> CatBoostClassifier:
    model = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=iterations,
        depth=6,
        learning_rate=0.15,
        cat_features=CATEGORICAL_FEATURES,
        one_hot_max_size=50,
        random_seed=42,
        thread_count=threads,
        allow_writing_files=False,
        verbose=50,
    )
    model.fit(features, labels)
    return model


def score_candidates(
    model: CatBoostClassifier, features: pd.DataFrame, *, threads: int,
) -> np.ndarray:
    """Получить E[target] с весами классов из условия задачи."""
    gains = np.asarray(model.classes_, dtype=np.float64)
    return model.predict_proba(features, thread_count=threads) @ gains
