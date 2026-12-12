"""Метрики ранжирования с теми же правилами, что в задании."""

import numpy as np
import pandas as pd


def rank_within_search(candidates: pd.DataFrame, score: str) -> pd.Series:
    """Вернуть позиции с единицы и тай-брейком по лексикографическому item_id."""
    ordered = candidates[["search_id", score, "item_id"]].sort_values(
        ["search_id", score, "item_id"], ascending=[True, False, True],
    )
    return ordered.groupby("search_id", sort=False).cumcount().add(1).reindex(candidates.index)


def _ideal_dcg(
    search_codes: np.ndarray, targets: np.ndarray, search_count: int, discounts: np.ndarray,
) -> np.ndarray:
    contacts = np.bincount(search_codes[targets == 3], minlength=search_count)
    openings = np.bincount(search_codes[targets == 1], minlength=search_count)
    prefix = np.r_[0.0, discounts.cumsum()]
    k = len(discounts)
    # В идеальном порядке сначала идут контакты, затем открытия.
    return 2 * prefix[contacts.clip(max=k)] + prefix[(contacts + openings).clip(max=k)]


def normalized_relevance(frame: pd.DataFrame, k: int = 10) -> pd.Series:
    """Вернуть target / IDCG выдачи для каждого кандидата."""
    if k < 1:
        raise ValueError("k должно быть положительным")
    if not frame["target"].isin([0, 1, 3]).all() or frame["search_id"].isna().any():
        raise ValueError("Нужны заполненные search_id и метки из набора 0, 1, 3")
    search_codes, search_ids = pd.factorize(frame["search_id"], sort=False)
    targets = frame["target"].to_numpy(dtype=np.int8)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    denominator = _ideal_dcg(search_codes, targets, len(search_ids), discounts)[search_codes]
    normalized = np.divide(targets, denominator, out=np.zeros(len(frame)), where=denominator > 0)
    return pd.Series(normalized, index=frame.index, name="normalized_relevance")


def ndcg_at_k_by_search(frame: pd.DataFrame, score_column: str, k: int = 10) -> pd.Series:
    """Вернуть NDCG по выдачам с действием, используя линейные веса 0/1/3."""
    if k < 1:
        raise ValueError("k должно быть положительным")
    if not frame["target"].isin([0, 1, 3]).all():
        raise ValueError("Ожидаются значения target из набора 0, 1, 3")
    scores = frame[score_column].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(scores).all():
        raise ValueError("Каждый скор должен быть конечным числом")

    search_codes, search_ids = pd.factorize(frame["search_id"], sort=False)
    if (search_codes < 0).any() or frame["item_id"].isna().any():
        raise ValueError("Идентификаторы выдачи и объявления должны быть заполнены")

    targets = frame["target"].to_numpy(dtype=np.int8)
    search_count = len(search_ids)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    ideal_dcg = _ideal_dcg(search_codes, targets, search_count, discounts)

    eligible = ideal_dcg > 0
    keep = eligible[search_codes]
    ranked = pd.DataFrame({
        "search": search_codes[keep],
        "item": frame.loc[keep, "item_id"].array,
        "score": scores[keep],
        "target": targets[keep],
    }).sort_values(["search", "score", "item"], ascending=[True, False, True])
    ranks = ranked.groupby("search", sort=False).cumcount().to_numpy()
    top = ranks < k
    dcg = np.bincount(
        ranked["search"].to_numpy()[top],
        weights=ranked["target"].to_numpy()[top] * discounts[ranks[top]],
        minlength=search_count,
    )
    return pd.Series(
        dcg[eligible] / ideal_dcg[eligible],
        index=pd.Index(search_ids[eligible], name="search_id"),
        name=f"NDCG@{k}",
    )
