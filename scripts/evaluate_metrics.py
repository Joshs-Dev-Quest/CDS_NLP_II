"""Evaluate robustness and format metrics from saved outputs, optionally logging to MLflow."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from nlp_project.evaluation.metrics import evaluate_metrics
from nlp_project.workflow_cli import (
    add_workflow_argument,
    selected_config,
    evaluation_options,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_workflow_argument(parser)
    parser.add_argument("--run-dir", type=Path, required=True)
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
    args = parser.parse_args(argv)
    try:
        # MLflow can print recovery messages; keep the JSON result parseable.
        with redirect_stdout(sys.stderr):
            result = evaluate_metrics(**evaluation_options(args, selected_config(args)))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 1 if result["tracking"]["status"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
