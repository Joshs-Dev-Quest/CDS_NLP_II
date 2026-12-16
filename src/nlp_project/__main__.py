"""Command-line data loading, validation, and model inference."""

import argparse
import json
import os
from pathlib import Path

from nlp_project.pipeline import run_experiment, run_pipeline
from nlp_project.tracking import resolve_tracking_config
from nlp_project.workflow_cli import (
    add_workflow_argument,
    selected_config,
    choose,
    prepared_paths,
    image_path,
    tracking_uri,
    path_setting,
    defaults,
)


def main(argv: list[str] | None = None, *, batch: bool = False) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("load", "smoke", "pilot", "main"))
    parser.add_argument(
        "--config",
        type=Path,
        help="Model configuration; overrides experiment.models_config (default: configs/models.toml)",
    )
    add_workflow_argument(parser)
    parser.add_argument(
        "--questions-csv",
        type=Path,
    )
    parser.add_argument(
        "--variants-csv",
        type=Path,
    )
    parser.add_argument("--image-dir", type=Path)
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
    try:
        workflow = selected_config(args, project_default=batch)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    if args.mode is None:
        fallback = (
            workflow.experiment.mode if workflow else ("pilot" if batch else "load")
        )
        args.mode = (
            "load"
            if args.upload_results is not None
            else choose(None, ("EXPERIMENT_MODE",), fallback)
        )
    if args.config is None and workflow is not None:
        args.config = workflow.experiment.models_config
    if args.config is None:
        args.config = Path("configs/models.toml")
    args.config = args.config.expanduser().resolve()
    if args.upload_results is not None:
        args.upload_results = args.upload_results.expanduser().resolve()
        if args.mode != "load" or args.output_dir is not None or args.tracking:
            parser.error(
                "--upload-results cannot be combined with inference mode, --output-dir, or --tracking"
            )
        from nlp_project.upload import upload_results

        try:
            recover = upload_results
            if (args.upload_results / "workflow.json").exists():
                from nlp_project.postprocess import complete_workflow

                recover = complete_workflow
            result = recover(
                args.upload_results,
                tracking_uri=tracking_uri(args.tracking_uri, workflow, job=batch),
                # Recovery belongs to the saved experiment. Defaults for new
                # inference must not retarget an existing run.
                experiment_name=args.experiment_name,
                run_name=args.run_name,
                timeout_seconds=args.tracking_timeout,
                dry_run=args.dry_run,
            )
        except (OSError, ValueError, TypeError, KeyError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
        return (
            0
            if result["status"]
            in {"uploaded", "already_uploaded", "validated", "complete"}
            else 1
        )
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
        args.questions_csv, args.variants_csv = prepared_paths(
            args, workflow, legacy=True
        )
        args.image_dir = image_path(args.image_dir, workflow, legacy=True)
        if args.mode != "load":
            args.tracking_uri = (
                tracking_uri(
                    args.tracking_uri,
                    workflow or (defaults() if batch else None),
                    job=batch,
                )
                if args.tracking or batch
                else args.tracking_uri
            )
            args.experiment_name = choose(
                args.experiment_name,
                ("EXPERIMENT_NAME",),
                workflow.mlflow.experiment if workflow else "map-vqa-robustness",
            )
            if args.output_dir is None and (workflow is not None or batch):
                from datetime import UTC, datetime
                from uuid import uuid4

                root = workflow.paths.runs if workflow else Path("runs")
                suffix = os.environ.get("SLURM_JOB_ID") if batch else None
                suffix = (
                    suffix or f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
                )
                args.output_dir = root / f"{args.mode}-{suffix}"
            if args.output_dir is not None:
                args.output_dir = path_setting(args.output_dir, (), args.output_dir)
            if batch and args.run_name is None:
                args.run_name = args.output_dir.name
        tracking = resolve_tracking_config(
            enabled=args.tracking or batch,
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
            workflow_config=workflow,
            postprocess=batch,
        )
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps(result, indent=2))
        return 0
    print(
        f"Inference {result.status}: {result.result_count} results in {result.output_dir}"
    )
    if result.workflow_status is not None:
        print(
            f"Workflow {result.workflow_status}; stage details: {result.output_dir / 'workflow.json'}"
        )
        return 0 if result.workflow_status == "complete" else 1
    return 0 if result.status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
