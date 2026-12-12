"""Признаки одного показа и сравнения с другими кандидатами в выдаче."""

import numpy as np
import pandas as pd


CATEGORICAL_FEATURES = ["category", "location_id"]
NUMERIC_FEATURES = [
    "pctr", "price", "item_age_days", "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


def build_baseline_features(candidates: pd.DataFrame) -> pd.DataFrame:
    """Использовать признаки текущей выдачи без истории целевой переменной."""
    features = candidates[NUMERIC_FEATURES].astype(np.float32)
    for column in CATEGORICAL_FEATURES:
        features[column] = pd.Categorical(candidates[column].fillna(-1).astype("int32"))

    search_codes = pd.factorize(candidates["search_id"], sort=False)[0]
    grouped = features.groupby(search_codes, sort=False)
    features["search_size"] = grouped["pctr"].transform("size").astype(np.float32)
    pctr = grouped["pctr"]
    features["pctr_rank"] = pctr.rank(method="min", ascending=False).astype(np.float32)
    features["pctr_rank_fraction"] = features["pctr_rank"] / features["search_size"]
    features["pctr_gap_to_best"] = pctr.transform("max") - features["pctr"]
    features["pctr_delta_from_mean"] = features["pctr"] - pctr.transform("mean")

    median_price = grouped["price"].transform("median")
    features["price_log_ratio_to_median"] = (
        np.log1p(features["price"].where(features["price"].ge(0)))
        - np.log1p(median_price.where(median_price.ge(0)))
    )
    features["price_rank_fraction"] = (
        grouped["price"].rank(method="average").astype(np.float32) / features["search_size"]
    )
    return features
