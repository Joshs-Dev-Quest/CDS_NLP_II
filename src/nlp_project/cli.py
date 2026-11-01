"""Command-line entry point for the project."""

import argparse
from importlib.metadata import version
from pathlib import Path

from nlp_project.pipeline import run_pipeline


def main() -> None:
    """Run the project CLI."""
    parser = argparse.ArgumentParser(
        prog="nlp-project",
        description="NLP experiments and pipelines for CDS NLP II.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('nlp-project')}"
    )
    parser.add_argument(
        "--questions-csv",
        type=Path,
        default=Path("data/processed/original_questions.csv"),
        help="Prepared original-question CSV file",
    )
    parser.add_argument(
        "--variants-csv",
        type=Path,
        default=Path("data/processed/question_variants.csv"),
        help="Prepared variant CSV file",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("data/raw/images"),
        help="Directory containing the map images",
    )
    args = parser.parse_args()

    try:
        dataset = run_pipeline(args.questions_csv, args.variants_csv, args.image_dir)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(status=1, message=f"Data loading failed: {error}\n")

    variant_count = 0
    for variants in dataset.variants_by_question.values():
        variant_count += len(variants)
    print(
        f"Loaded {len(dataset.questions)} original questions and {variant_count} variants."
    )
