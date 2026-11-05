"""Command-line data loading, validation, and model inference."""

import argparse
import json
from pathlib import Path

from nlp_project.pipeline import run_experiment, run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("load", "smoke", "pilot", "main"), default="load"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/models.toml"))
    parser.add_argument(
        "--questions-csv",
        type=Path,
        default=Path("data/processed/original_questions.csv"),
    )
    parser.add_argument(
        "--variants-csv",
        type=Path,
        default=Path("data/processed/question_variants.csv"),
    )
    parser.add_argument("--image-dir", type=Path, default=Path("data/raw/images"))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("qwen", "internvl"),
        default=["qwen", "internvl"],
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inference inputs/config without loading weights or writing results",
    )
    args = parser.parse_args(argv)
    if args.mode == "load" and args.dry_run:
        parser.error("--dry-run requires --mode smoke, pilot, or main")
    try:
        if args.mode == "load":
            dataset = run_pipeline(
                args.questions_csv, args.variants_csv, args.image_dir
            )
            variants = sum(map(len, dataset.variants_by_question.values()))
            print(
                f"Loaded {len(dataset.questions)} original questions and {variants} variants."
            )
            return 0
        result = run_experiment(
            questions_csv=args.questions_csv,
            variants_csv=args.variants_csv,
            image_dir=args.image_dir,
            config_path=args.config,
            mode=args.mode,
            models=tuple(args.models),
            output_dir=args.output_dir,
            dry_run=args.dry_run,
        )
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps(result, indent=2))
        return 0
    print(f"{result.status}: {result.result_count} results in {result.output_dir}")
    return 0 if result.status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
