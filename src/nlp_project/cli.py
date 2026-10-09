"""Command-line entry point for the project."""

import argparse
from importlib.metadata import version


def main() -> None:
    """Run the project CLI."""
    parser = argparse.ArgumentParser(
        prog="nlp-project",
        description="NLP experiments and pipelines for CDS NLP II.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('nlp-project')}"
    )
    parser.parse_args()
    print("NLP project is ready. No pipeline configured yet.")
