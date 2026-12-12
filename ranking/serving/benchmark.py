"""Измерение задержки инференса на тестовых выдачах."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ranking.data.dataset import load_candidates
from ranking.serving.predictor import SearchRanker


def measure_latency(
    model: SearchRanker, test: pd.DataFrame, reference: pd.Series | None = None,
    *, sample_size: int = 500,
) -> pd.DataFrame:
    groups = test.groupby("search_id", sort=False).indices
    keys = list(groups)
    rng = np.random.default_rng(42)
    selected = list(rng.choice(keys, size=min(sample_size, len(keys)), replace=False))
    largest = max(keys, key=lambda key: len(groups[key]))
    selected.append(largest)
    for key in keys[:10]:
        model.predict(test.iloc[groups[key]])
    rows = []
    for key in selected:
        group = test.iloc[groups[key]]
        start = perf_counter()
        ranked = model.predict(group)
        ms = (perf_counter() - start) * 1000
        if reference is not None:
            actual = ranked.set_index(["search_id", "item_id"]).score
            np.testing.assert_array_equal(actual.values, reference.reindex(actual.index).values)
        rows.append((key, len(group), ms))
    return pd.DataFrame(rows, columns=["search_id", "size", "ms"])


def main():
    root = Path.cwd()
    directory = root / "artifacts/serving"
    model = SearchRanker(directory)
    test = load_candidates(root / "data", "test")
    reference_path = root / "submission.csv"
    if not reference_path.exists():
        reference_path = root / "artifacts/submission/submission.csv"
    reference = pd.read_csv(reference_path).set_index(["search_id", "item_id"]).score if reference_path.exists() else None
    result = measure_latency(model, test, reference)
    result.to_csv(directory / "latency.csv", index=False)
    print(result.ms.describe(percentiles=[0.5, 0.95, 0.99]))
    print("Largest test search:", result.iloc[-1].to_dict())
