"""Ранжирование одной выдачи сохранённым ансамблем CatBoost."""
from pathlib import Path

import pandas as pd

from ranking.models.ensemble import RankingEnsemble


class SearchRanker:
    def __init__(self, directory: Path):
        self.model = RankingEnsemble.load(directory)

    def predict(self, candidates: pd.DataFrame) -> pd.DataFrame:
        if candidates.empty or candidates.search_id.nunique() != 1 or candidates.search_id.isna().any():
            raise ValueError("Ожидается одна непустая выдача с заполненным search_id")
        return self.model.predict(candidates).sort_values(["score", "item_id"], ascending=[False, True])
