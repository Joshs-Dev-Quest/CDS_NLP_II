"""Shared command-line resolution: explicit arguments > environment > TOML.

Only explicitly selected configs (flag or CONFIG) are loaded. Legacy Python
entry points can still run without a personal config. No paths are created here.
"""

import argparse
import os
from pathlib import Path

from nlp_project.workflow_config import default_workflow_config, load_workflow_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def add_workflow_argument(parser):
    parser.add_argument(
        "--workflow-config",
        type=Path,
        help="Central workflow TOML (or CONFIG environment variable)",
    )


def selected_config(args, *, project_default=False):
    path = args.workflow_config
    if path is None:
        path = os.environ.get("CONFIG") or None
    if (
        path is None
        and project_default
        and (PROJECT_ROOT / "configs/workflow.toml").is_file()
    ):
        path = PROJECT_ROOT / "configs/workflow.toml"
    return load_workflow_config(path) if path is not None else None


def defaults(*, base=None):
    return default_workflow_config(PROJECT_ROOT if base is None else base)


def choose(explicit, environment, fallback):
    if explicit is not None:
        return explicit
    for name in environment:
        if os.environ.get(name):
            return os.environ[name]
    return fallback


def path_setting(explicit, environment, fallback):
    # CLI/environment paths belong to the caller's working directory. Config
    # paths have already been resolved against the config directory by the loader.
    return Path(choose(explicit, environment, fallback)).expanduser().resolve()


def prepared_paths(args, workflow, *, legacy=False):
    config = workflow or defaults()
    prepared = path_setting(None, ("REVIEW_OUTPUT_DIR",), config.paths.prepared_data)
    if legacy and workflow is None and not os.environ.get("REVIEW_OUTPUT_DIR"):
        prepared = Path("data/03-prepared").resolve()
    return (
        path_setting(args.questions_csv, (), prepared / "original_questions.csv"),
        path_setting(
            getattr(args, "variants_csv", None), (), prepared / "variant_questions.csv"
        ),
    )


def image_path(explicit, workflow, *, legacy=False):
    fallback = (workflow or defaults()).paths.images
    if legacy and workflow is None:
        fallback = Path("data/raw/images")
    return path_setting(explicit, ("REVIEW_IMAGE_DIR",), fallback)


def tracking_uri(explicit, workflow, *, job=False):
    fallback = None
    if workflow is not None:
        fallback = (
            workflow.mlflow.job_tracking_uri if job else workflow.mlflow.tracking_uri
        )
    return choose(
        explicit, ("EXPERIMENT_TRACKING_URI", "MLFLOW_TRACKING_URI"), fallback
    )


def conversion_options(args, workflow):
    # Without a workflow file, source-metadata defaults retain the original
    # script's caller-relative data/ paths.
    config = workflow or defaults(base=Path.cwd())
    return {
        "resolved_csv": path_setting(
            args.resolved_csv, ("REVIEW_CSV",), config.paths.review_csv
        ),
        "originals_csv": path_setting(
            args.originals_csv, ("REVIEW_ORIGINALS_CSV",), config.paths.originals_csv
        ),
        "variants_csv": path_setting(
            args.variants_csv, ("REVIEW_VARIANTS_CSV",), config.paths.variants_csv
        ),
        "image_dir": image_path(args.image_dir, workflow),
        "output_dir": path_setting(
            args.output_dir, ("REVIEW_OUTPUT_DIR",), config.paths.prepared_data
        ),
        "exclude_originals_csv": args.exclude_originals_csv,
        "approved_only": args.approved_only,
    }


def evaluation_options(args, workflow, *, variants=True):
    options = {
        "run_dir": args.run_dir.expanduser().resolve(),
        "questions_csv": path_setting(args.questions_csv, (), args.questions_csv)
        if args.questions_csv is not None
        else None,
        "log_mlflow": args.log_mlflow,
        "tracking_uri": tracking_uri(args.tracking_uri, workflow)
        if args.log_mlflow
        else None,
    }
    if variants:
        options["variants_csv"] = (
            path_setting(args.variants_csv, (), args.variants_csv)
            if args.variants_csv is not None
            else None
        )
        options.update(statistics_options(args, workflow))
    return options


def statistics_options(args, workflow):
    config = workflow.evaluation.statistics if workflow else None
    return {
        "statistics_enabled": choose(
            getattr(args, "statistics", None), (), config.enabled if config else None
        ),
        "statistics_seed": choose(
            getattr(args, "statistics_seed", None), (), config.seed if config else None
        ),
    }


def readable(path, *, directory=False):
    path = Path(path)
    valid = path.is_dir() if directory else path.is_file()
    if not valid or not os.access(path, os.R_OK | (os.X_OK if directory else 0)):
        kind = "directory" if directory else "file"
        raise ValueError(f"Required readable {kind} is unavailable: {path}")


def writable_destination(path):
    """Check the nearest existing directory without creating anything."""
    ancestor = Path(path)
    while not ancestor.exists():
        ancestor = ancestor.parent
    if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
        raise ValueError(f"Destination is not writable: {path} (check {ancestor})")


def check_config(
    workflow, use="syntax", run_dir=None, questions_csv=None, variants_csv=None
):
    """Check only resources used by the selected operation."""
    config = workflow
    if use == "syntax":
        return
    if use == "server":
        from nlp_project.mlflow_hosting import check_server_paths, server_settings

        check_server_paths(server_settings(config, argparse.Namespace()))
        return
    if use == "evaluation":
        from nlp_project.run_inputs import evaluation_paths

        if run_dir is None:
            raise ValueError("Evaluation checks require --run-dir (make: RUN_DIR=...)")
        run_dir = Path(run_dir).expanduser().resolve()
        for path in evaluation_paths(run_dir, questions_csv, variants_csv):
            readable(path)
        for name in ("metadata.json", "results.jsonl"):
            readable(run_dir / name)
        writable_destination(run_dir)
        return
    if use == "convert":
        args = argparse.Namespace(
            resolved_csv=None,
            originals_csv=None,
            variants_csv=None,
            image_dir=None,
            output_dir=None,
            exclude_originals_csv=None,
            approved_only=False,
        )
        options = conversion_options(args, config)
        for key in ("resolved_csv", "originals_csv", "variants_csv"):
            readable(options[key])
        readable(options["image_dir"], directory=True)
        writable_destination(options["output_dir"])
        return
    args = argparse.Namespace(questions_csv=None, variants_csv=None)
    for path in prepared_paths(args, config):
        readable(path)
    if use == "experiment":
        from nlp_project.models.config import load_model_config

        load_model_config(config.experiment.models_config)
        readable(image_path(None, config), directory=True)
        writable_destination(config.paths.runs)
