"""Обучение финальной модели, временная проверка и создание сабмита."""
import argparse
from pathlib import Path


from pack_submission import align_predictions, pack_submission
from ranking.data import load_candidates, load_sample_keys
from ranking.ensemble import RankingEnsemble
from ranking.metrics import ndcg_at_k_by_search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "validate", "submit"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/serving"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/submission"))
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть положительным")

    if args.command == "train":
        RankingEnsemble.fit(load_candidates(args.data, "train"), threads=args.threads).save(args.models)
    elif args.command == "validate":
        train = load_candidates(args.data, "train")
        for split, fit_days, days in [("days_3_4", (0, 1), (3, 4)), ("day_2", (0,), (2,))]:
            validation = train.loc[train.day.isin(days)]
            model = RankingEnsemble.fit(train.loc[train.day.isin(fit_days)], threads=args.threads)
            scored = model.predict(validation, threads=args.threads).assign(target=validation.target)
            score = ndcg_at_k_by_search(scored, "score")
            pctr = ndcg_at_k_by_search(validation, "pctr")
            print(f"{split}  NDCG@10={score.mean():.8f}  pctr={pctr.mean():.8f}  searches={len(score)}")
    else:
        test = load_candidates(args.data, "test")
        predictions = RankingEnsemble.load(args.models).predict(test, threads=args.threads)
        submission = align_predictions(load_sample_keys(args.data), predictions)
        submission["score"] = submission.score.astype("int64")
        compact = pack_submission(submission)
        args.output.mkdir(parents=True, exist_ok=True)
        submission.to_csv(args.output / "submission.csv", index=False, mode="x")
        with (args.output / "submission-top10.txt").open("x", encoding="ascii") as output:
            output.write(compact)


if __name__ == "__main__":
    main()
