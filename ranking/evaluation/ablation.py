"""Воспроизводимое сравнение блоков признаков на одном CatBoostClassifier."""
from pathlib import Path

import pandas as pd

from ranking.data.dataset import load_candidates
from ranking.features.pipeline import build_features
from ranking.models.classifier import fit_baseline, score_candidates

from .metrics import ndcg_at_k_by_search


def compare_feature_blocks(data_dir: Path, *, threads: int) -> pd.DataFrame:
    train = load_candidates(data_dir, "train")
    fit = train.loc[train.day.isin([0, 1])]
    evaluation = train.loc[train.day.isin([3, 4])]
    results = {"pctr": ndcg_at_k_by_search(evaluation, "pctr")}
    for name, lexical, trigrams in (
        ("tabular", False, False),
        ("lexical", True, False),
        ("trigrams", True, True),
    ):
        fit_features = build_features(fit, lexical=lexical, trigrams=trigrams)
        eval_features = build_features(evaluation, lexical=lexical, trigrams=trigrams)
        model = fit_baseline(fit_features, fit.target, iterations=150, threads=threads)
        ranking = evaluation.assign(score=score_candidates(model, eval_features, threads=threads))
        results[name] = ndcg_at_k_by_search(ranking, "score")
    per_search = pd.DataFrame(results)
    return pd.DataFrame({
        "searches": len(per_search),
        "ndcg_at_10": per_search.mean(),
        "delta_vs_pctr": per_search.mean() - per_search.pctr.mean(),
    }).rename_axis("model")
