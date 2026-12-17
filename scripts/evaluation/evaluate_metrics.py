"""Evaluate robustness and format metrics from saved outputs, optionally logging to MLflow."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from nlp_project.evaluation.metrics import evaluate_metrics
from nlp_project.evaluation.remote import evaluate_run
from nlp_project.workflow_cli import (
    add_workflow_argument,
    selected_config,
    evaluation_options,
    tracking_uri,
    defaults,
    statistics_options,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_workflow_argument(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path)
    source.add_argument("--run-id", help="Existing MLflow parent or model run ID")
    parser.add_argument(
        "--questions-csv",
        type=Path,
        help="Explicit legacy fallback; new runs use saved CSVs",
    )
    parser.add_argument(
        "--variants-csv",
        type=Path,
        help="Explicit legacy fallback; new runs use saved CSVs",
    )
    parser.add_argument("--log-mlflow", action="store_true")
    parser.add_argument("--tracking-uri")
    parser.add_argument(
        "--statistics",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable hypothesis tests; overrides workflow config",
    )
    parser.add_argument(
        "--statistics-seed", type=int, help="Bootstrap seed; permutation uses seed + 1"
    )
    args = parser.parse_args(argv)
    try:
        # MLflow can print recovery messages; keep the JSON result parseable.
        with redirect_stdout(sys.stderr):
            workflow = selected_config(args)
            if args.run_id is not None:
                result = evaluate_run(
                    run_id=args.run_id,
                    tracking_uri=tracking_uri(args.tracking_uri, workflow),
                    cache_dir=(workflow or defaults()).paths.evaluation_cache,
                    questions_csv=args.questions_csv,
                    variants_csv=args.variants_csv,
                    log_mlflow=args.log_mlflow,
                    **statistics_options(args, workflow),
                )
            else:
                result = evaluate_metrics(**evaluation_options(args, workflow))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 1 if result["tracking"]["status"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
