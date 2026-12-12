"""Обучение, сериализация и пакетный скоринг финальной смеси."""
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker

from ranking.models.classifier import fit_baseline, score_candidates
from ranking.data.dataset import KEY_COLUMNS
from ranking.evaluation.metrics import normalized_relevance, rank_within_search
from ranking.features.pipeline import build_features
from ranking.models.ranker import RANKER_LOSS, fit_ranker

MODEL_FILES = ("classifier.cbm", "yetirank.cbm", "softmax.cbm")


class RankingEnsemble:
    def __init__(self, classifier, yetirank, softmax):
        self.classifier = classifier
        self.rankers = (yetirank, softmax)

    @classmethod
    def fit(cls, train: pd.DataFrame, *, threads: int):
        features = build_features(train)
        classifier = fit_baseline(features, train.target, iterations=150, threads=threads)
        yetirank = fit_ranker(features, train.target, train.search_id,
                              iterations=100, threads=threads, loss_function=RANKER_LOSS)
        softmax = fit_ranker(features, normalized_relevance(train), train.search_id,
                             iterations=100, threads=threads, loss_function="QuerySoftMax")
        return cls(classifier, yetirank, softmax)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for model, filename in zip((self.classifier, *self.rankers), MODEL_FILES):
            model.save_model(str(directory / filename))

    @classmethod
    def load(cls, directory: Path):
        models = (CatBoostClassifier(), CatBoostRanker(), CatBoostRanker())
        for model, filename in zip(models, MODEL_FILES):
            model.load_model(str(directory / filename))
        return cls(*models)

    def component_ranks(self, candidates: pd.DataFrame, *, threads: int = 1) -> pd.DataFrame:
        features = build_features(candidates)
        output = candidates[KEY_COLUMNS].copy()
        scores = [score_candidates(self.classifier, features, threads=threads)]
        scores.extend(model.predict(features, thread_count=threads) for model in self.rankers)
        ranks = {
            name: rank_within_search(output.assign(score=prediction), "score")
            for name, prediction in zip(("classifier", "yetirank", "softmax"), scores)
        }
        return pd.DataFrame(ranks, index=candidates.index)

    def predict(self, candidates: pd.DataFrame, *, threads: int = 1) -> pd.DataFrame:
        ranks = self.component_ranks(candidates, threads=threads)
        return candidates[KEY_COLUMNS].assign(score=-ranks.sum(axis=1))
