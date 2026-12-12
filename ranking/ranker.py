"""Обучение CatBoostRanker и сравнение с классификатором на тех же признаках."""

from catboost import CatBoostRanker, Pool
import numpy as np
import pandas as pd

from .features import CATEGORICAL_FEATURES, build_baseline_features
from .text_features import build_text_features
from .trigrams import build_trigram_features


RANKER_LOSS = "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition;permutations=3"


def build_ranker_features(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([build_baseline_features(frame), build_text_features(frame), build_trigram_features(frame)], axis=1)


def fit_ranker(
    features: pd.DataFrame, labels: pd.Series, search_ids: pd.Series, *, iterations: int, threads: int,
    loss_function: str = RANKER_LOSS,
) -> CatBoostRanker:
    """Обучить модель, передав CatBoost непрерывные группы кандидатов."""
    group_ids, _ = pd.factorize(search_ids, sort=False)
    if (group_ids < 0).any():
        raise ValueError("Для обучения ранжировщика нужен search_id у каждого кандидата")
    order = np.argsort(group_ids, kind="stable")
    pool = Pool(
        features.iloc[order], label=labels.iloc[order], group_id=group_ids[order],
        cat_features=CATEGORICAL_FEATURES,
    )
    model = CatBoostRanker(
        loss_function=loss_function,
        iterations=iterations,
        depth=6,
        learning_rate=0.15,
        one_hot_max_size=50,
        random_seed=42,
        thread_count=threads,
        allow_writing_files=False,
        verbose=50,
    )
    model.fit(pool)
    return model
