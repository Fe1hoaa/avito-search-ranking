"""Признаки совпадения запроса с заголовком объявления."""

from functools import lru_cache
import re

import numpy as np
import pandas as pd


TOKEN_PATTERN = re.compile(r"[^\W_]+")
NUMBER_PATTERN = re.compile(r"\d+")
TEXT_FEATURES = [
    "query_token_count", "title_token_count", "query_token_coverage", "title_token_coverage",
    "query_prefix_coverage", "query_number_count", "query_number_coverage",
    "query_model_coverage", "query_exact_phrase",
]


@lru_cache(maxsize=32768)
def _text_parts(text: str) -> tuple[str, set[str], set[str], set[str], set[str]]:
    tokens = TOKEN_PATTERN.findall(text.casefold().replace("ё", "е"))
    words = set(tokens)
    prefixes = {word[:4] for word in words if word.isalpha()}
    numbers = set(NUMBER_PATTERN.findall(text))
    models = {word for word in words if not word.isalpha() and not word.isdigit()}
    return " ".join(tokens), words, prefixes, numbers, models


def build_text_features(candidates: pd.DataFrame) -> pd.DataFrame:
    values = np.empty((len(candidates), len(TEXT_FEATURES)), dtype=np.float32)
    queries = candidates["query"].fillna("").array
    titles = candidates["title"].fillna("").array
    for row, (query, title) in enumerate(zip(queries, titles)):
        query_phrase, query_words, query_prefixes, query_numbers, query_models = _text_parts(query)
        title_phrase, title_words, title_prefixes, title_numbers, title_models = _text_parts(title)
        shared_words = len(query_words & title_words)
        values[row] = (
            len(query_words),
            len(title_words),
            shared_words / max(len(query_words), 1),
            shared_words / max(len(title_words), 1),
            len(query_prefixes & title_prefixes) / max(len(query_prefixes), 1),
            len(query_numbers),
            len(query_numbers & title_numbers) / max(len(query_numbers), 1),
            len(query_models & title_models) / max(len(query_models), 1),
            float(bool(query_phrase) and f" {query_phrase} " in f" {title_phrase} "),
        )

    features = pd.DataFrame(values, index=candidates.index, columns=TEXT_FEATURES)
    search_codes = pd.factorize(candidates["search_id"], sort=False)[0]
    grouped = features.groupby(search_codes, sort=False)
    for name in ("query_token_coverage", "query_prefix_coverage"):
        features[f"{name}_gap_to_best"] = grouped[name].transform("max") - features[name]
    _text_parts.cache_clear()
    return features
