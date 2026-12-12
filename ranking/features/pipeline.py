"""Матрицы признаков для контролируемых сравнений и финальной модели."""

import pandas as pd

from .lexical import build_text_features
from .tabular import build_baseline_features
from .trigrams import build_trigram_features


def build_features(frame: pd.DataFrame, *, lexical: bool = True, trigrams: bool = True) -> pd.DataFrame:
    blocks = [build_baseline_features(frame)]
    if lexical:
        blocks.append(build_text_features(frame))
    if trigrams:
        blocks.append(build_trigram_features(frame))
    return pd.concat(blocks, axis=1)
