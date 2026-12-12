"""Символьное совпадение запроса и заголовка."""

from functools import lru_cache

import numpy as np
import pandas as pd

from ranking.features.lexical import TOKEN_PATTERN


@lru_cache(maxsize=16384)
def _character_trigrams(text: str) -> frozenset[str]:
    tokens = TOKEN_PATTERN.findall(text.casefold().replace("ё", "е"))
    return frozenset(token[i:i + 3] for token in tokens for i in range(len(token) - 2))


def build_trigram_features(candidates: pd.DataFrame) -> pd.DataFrame:
    queries = candidates["query"].fillna("").array
    titles = candidates["title"].fillna("").array
    values = np.empty((len(candidates), 2), dtype=np.float32)
    for row, (query, title) in enumerate(zip(queries, titles)):
        requested = _character_trigrams(query)
        offered = _character_trigrams(title)
        overlap = len(requested & offered)
        values[row] = overlap / max(len(requested), 1), 2 * overlap / max(len(requested) + len(offered), 1)

    features = pd.DataFrame(values, index=candidates.index, columns=["query_trigram_coverage", "trigram_dice"])
    coverage = features["query_trigram_coverage"]
    best = coverage.groupby(candidates["search_id"], sort=False).transform("max")
    features["query_trigram_gap_to_best"] = best - coverage
    _character_trigrams.cache_clear()
    return features
