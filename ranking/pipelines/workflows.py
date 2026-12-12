"""Офлайн-пайплайн от архивов данных до отчёта или сабмита."""
from pathlib import Path

import pandas as pd

from ranking.data.dataset import load_candidates, load_sample_keys
from ranking.models.ensemble import RankingEnsemble
from ranking.evaluation.metrics import ndcg_at_k_by_search
from ranking.pipelines.submission import align_predictions, pack_submission


TEMPORAL_SPLITS = (
    ("days_3_4", (0, 1), (3, 4)),
    ("day_2", (0,), (2,)),
)


def train_ensemble(data_dir: Path, model_dir: Path, *, threads: int) -> None:
    train = load_candidates(data_dir, "train")
    RankingEnsemble.fit(train, threads=threads).save(model_dir)


def validate_ensemble(data_dir: Path, *, threads: int) -> pd.DataFrame:
    train = load_candidates(data_dir, "train")
    rows = []
    for split, fit_days, validation_days in TEMPORAL_SPLITS:
        validation = train.loc[train.day.isin(validation_days)]
        fit = train.loc[train.day.isin(fit_days)]
        model = RankingEnsemble.fit(fit, threads=threads)
        ranks = model.component_ranks(validation, threads=threads)
        scored = validation.assign(
            **{name: -ranks[name] for name in ranks},
            two_models=-ranks[["classifier", "yetirank"]].sum(axis=1),
            ensemble=-ranks.sum(axis=1),
        )
        for name in ("pctr", *ranks, "two_models", "ensemble"):
            metric = ndcg_at_k_by_search(scored, name)
            rows.append({
                "split": split, "model": name,
                "ndcg_at_10": metric.mean(), "searches": len(metric),
            })
    return pd.DataFrame(rows)


def create_submission(data_dir: Path, model_dir: Path, output_dir: Path, *, threads: int) -> None:
    test = load_candidates(data_dir, "test")
    predictions = RankingEnsemble.load(model_dir).predict(test, threads=threads)
    submission = align_predictions(load_sample_keys(data_dir), predictions)
    submission["score"] = submission.score.astype("int64")
    compact = pack_submission(submission)

    csv_path = output_dir / "submission.csv"
    packed_path = output_dir / "submission-top10.txt"
    if csv_path.exists() or packed_path.exists():
        raise FileExistsError(f"Файлы сабмита уже существуют в {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    submission.to_csv(csv_path, index=False, mode="x")
    with packed_path.open("x", encoding="ascii") as output:
        output.write(compact)
