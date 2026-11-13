"""Command-line data loading, validation, and model inference."""

import argparse
import json
from pathlib import Path

from nlp_project.pipeline import run_experiment, run_pipeline
from nlp_project.tracking import resolve_tracking_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("load", "smoke", "pilot", "main"), default="load"
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Model configuration; overrides experiment.models_config (default: configs/models.toml)",
    )
    parser.add_argument(
        "--workflow-config",
        type=Path,
        help="Central workflow TOML; currently validates settings and supplies the model config path",
    )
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
        "--upload-results", type=Path, help="Upload a saved run without inference"
    )
    parser.add_argument(
        "--tracking-timeout",
        type=int,
        help="HTTP connect/read timeout in seconds (default: 5)",
    )
    parser.add_argument(
        "--tracking", action="store_true", help="Enable MLflow tracking"
    )
    parser.add_argument(
        "--tracking-uri", help="HTTP(S) URI; overrides MLFLOW_TRACKING_URI"
    )
    parser.add_argument("--experiment-name")
    parser.add_argument("--run-name")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inference inputs/config without loading weights or writing results",
    )
    args = parser.parse_args(argv)
    if args.workflow_config is not None:
        from nlp_project.workflow_config import load_workflow_config

        try:
            workflow = load_workflow_config(args.workflow_config)
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        if args.config is None:
            args.config = workflow.experiment.models_config
    if args.config is None:
        args.config = Path("configs/models.toml")
    if args.upload_results is not None:
        if args.mode != "load" or args.output_dir is not None or args.tracking:
            parser.error(
                "--upload-results cannot be combined with inference mode, --output-dir, or --tracking"
            )
        from nlp_project.upload import upload_results

        try:
            result = upload_results(
                args.upload_results,
                tracking_uri=args.tracking_uri,
                experiment_name=args.experiment_name,
                run_name=args.run_name,
                timeout_seconds=args.tracking_timeout,
                dry_run=args.dry_run,
            )
        except (OSError, ValueError, TypeError, KeyError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
        return 1 if result["status"] == "error" else 0
    if args.mode == "load" and args.dry_run:
        parser.error("--dry-run requires --mode smoke, pilot, or main")
    if args.mode == "load" and (
        args.tracking
        or args.tracking_uri is not None
        or args.run_name is not None
        or args.experiment_name is not None
        or args.tracking_timeout is not None
    ):
        parser.error("tracking options require --mode smoke, pilot, or main")
    try:
        tracking = resolve_tracking_config(
            enabled=args.tracking,
            tracking_uri=args.tracking_uri,
            experiment_name=args.experiment_name
            if args.experiment_name is not None
            else "map-vqa-robustness",
            run_name=args.run_name,
            timeout_seconds=args.tracking_timeout
            if args.tracking_timeout is not None
            else 5,
        )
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
            tracking=tracking,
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
