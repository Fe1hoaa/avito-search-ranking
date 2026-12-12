"""Проверка строк сводки по исходным отчётам прогонов."""
from pathlib import Path

import pandas as pd


def load_experiment_results(directory: Path) -> pd.DataFrame:
    results = pd.read_csv(directory / "experiments.csv", keep_default_na=False)
    for source, entries in results.groupby("source", sort=False):
        measurements = pd.read_csv(directory / source, index_col=0)
        for entry in entries.itertuples(index=False):
            actual = measurements.at[entry.source_row, entry.metric_column]
            if abs(actual - entry.ndcg_at_10) > 1e-12:
                raise ValueError(f"{source}: не совпал результат {entry.experiment}")
            if entry.control_selector:
                control_row, _, column = entry.control_selector.rpartition(":")
                control = measurements.at[control_row or entry.source_row, column]
                if abs(control - float(entry.control_ndcg_at_10)) > 1e-12:
                    raise ValueError(f"{source}: не совпал контроль {entry.experiment}")
    results["control_ndcg_at_10"] = pd.to_numeric(results.control_ndcg_at_10)
    results["delta"] = results.ndcg_at_10 - results.control_ndcg_at_10
    return results
