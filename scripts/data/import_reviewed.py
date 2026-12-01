"""Convert an export into original/variant CSVs; keep all rows by default."""

import argparse
import json
from pathlib import Path

from nlp_project.data.review_import import import_reviews
from nlp_project.workflow_cli import (
    add_workflow_argument,
    selected_config,
    conversion_options,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_workflow_argument(parser)
    parser.add_argument("--resolved-csv", type=Path)
    parser.add_argument("--originals-csv", type=Path)
    parser.add_argument("--variants-csv", type=Path)
    parser.add_argument("--exclude-originals-csv", type=Path)
    parser.add_argument(
        "--approved-only",
        action="store_true",
        help="Optionally keep only pipeline_ready=true and final_label=true",
    )
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        report = import_reviews(**conversion_options(args, selected_config(args)))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
