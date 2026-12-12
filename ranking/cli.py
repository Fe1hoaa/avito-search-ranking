"""Аргументы и команды офлайн-пайплайна."""
import argparse
from pathlib import Path

from ranking.evaluation.ablation import compare_feature_blocks
from ranking.pipelines.workflows import create_submission, train_ensemble, validate_ensemble


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "validate", "ablate", "submit"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/serving"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/submission"))
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть положительным")

    if args.command == "train":
        train_ensemble(args.data, args.models, threads=args.threads)
    elif args.command == "validate":
        report = validate_ensemble(args.data, threads=args.threads)
        print(report.to_string(index=False, float_format="{:.8f}".format))
    elif args.command == "ablate":
        report = compare_feature_blocks(args.data, threads=args.threads)
        print(report.to_string(float_format="{:.8f}".format))
    else:
        create_submission(args.data, args.models, args.output, threads=args.threads)
