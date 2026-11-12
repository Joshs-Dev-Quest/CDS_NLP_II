"""Import approved resolved-review rows; validate local files without models."""

import argparse
import json
from pathlib import Path

from nlp_project.data.review_import import import_reviews


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolved-csv", type=Path, required=True)
    parser.add_argument(
        "--originals-csv", type=Path, default=Path("data/original_questions.csv")
    )
    parser.add_argument(
        "--variants-csv", type=Path, default=Path("data/variant_questions.csv")
    )
    parser.add_argument("--exclude-originals-csv", type=Path)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = import_reviews(**vars(args))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
