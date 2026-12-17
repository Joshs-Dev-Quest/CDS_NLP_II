#!/usr/bin/env python3
"""Join variant questions with their original questions for review in Potato.

Reads the prepared original-question and variant CSVs, joins variants to their
originals via original_question_id → question_id, and writes a combined CSV
that includes the original question text and a full image URL per variant.

The script is idempotent: it reads the source files, never modifies them, and
writes to a separate output file. Missing original references are reported as
errors; the script stops if any variant cannot be linked.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

DEFAULT_QUESTIONS = "data/01-source/original_questions.csv"
DEFAULT_VARIANTS = "data/01-source/variant_questions.csv"
DEFAULT_OUTPUT = "data/02-review/review_combined.csv"
DEFAULT_BASE_URL = (
    "https://raw.githubusercontent.com/CoRAL-ASU/MapVerse/main/data/imgs/"
)


def to_raw_url(url: str) -> str:
    """Convert a GitHub blob URL to a raw URL; leave other URLs unchanged.

    Accepts URLs of the form
        https://github.com/<org>/<repo>/blob/<ref>/<path>
    and returns
        https://raw.githubusercontent.com/<org>/<repo>/<ref>/<path>
    URLs that do not match this pattern are returned as-is.
    """
    marker = "github.com/"
    blob = "/blob/"
    if marker in url and blob in url:
        prefix, rest = url.split(marker, 1)
        org_repo, rest = rest.split(blob, 1)
        ref, path = rest.split("/", 1)
        return f"https://raw.githubusercontent.com/{org_repo}/{ref}/{path}"
    return url


def build_image_url(image_path: str, base_url: str) -> str:
    """Return a full URL for a relative image path, preserving subdirectories."""
    base = base_url.rstrip("/") + "/"
    relative = str(image_path).lstrip("/")
    return base + relative


def load_csv(path: Path, role: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{role} not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df.empty:
        raise ValueError(f"{role} is empty: {path}")
    return df


def join_variants_with_originals(
    questions: pd.DataFrame,
    variants: pd.DataFrame,
) -> pd.DataFrame:
    """Attach original question text, image path, and metadata to each variant.

    Columns from the original CSV are suffixed with ``_orig`` to avoid
    collisions with variant columns. Only the fields needed for review are
    pulled across; everything else stays in the original file.
    """
    required_variant = {"variant_id", "original_question_id", "question"}
    missing = required_variant - set(variants.columns)
    if missing:
        raise ValueError(f"Variant CSV is missing required columns: {sorted(missing)}")
    required_original = {"question_id", "question", "image_path"}
    missing = required_original - set(questions.columns)
    if missing:
        raise ValueError(f"Original CSV is missing required columns: {sorted(missing)}")

    originals = questions[
        ["question_id", "question", "image_path", "map_id", "map_type"]
    ].rename(
        columns={
            "question_id": "original_question_id_lookup",
            "question": "original_question",
        }
    )

    merged = variants.merge(
        originals,
        left_on="original_question_id",
        right_on="original_question_id_lookup",
        how="left",
        validate="many_to_one",
    )

    orphans = merged["original_question"].isna()
    if orphans.any():
        orphan_ids = merged.loc[orphans, "original_question_id"].unique().tolist()
        raise ValueError(
            f"{orphans.sum()} variant(s) reference missing original questions: "
            f"{orphan_ids[:10]}"
        )

    merged = merged.drop(columns=["original_question_id_lookup"])
    return merged


def add_image_urls(df: pd.DataFrame, base_url: str) -> pd.DataFrame:
    df = df.copy()
    df["image_url"] = df["image_path"].apply(lambda p: build_image_url(p, base_url))
    return df


def summarise(df: pd.DataFrame, originals: pd.DataFrame) -> None:
    variant_count = len(df)
    original_count = df["original_question_id"].nunique()
    ready = (df.get("review_status") == "ready_for_two_reviews").sum()
    print(f"  Variants written:          {variant_count}")
    print(f"  Distinct originals used:   {original_count} (of {len(originals)})")
    print(f"  Ready for review:          {ready}")
    reviewed = (
        df.get("review_status", pd.Series(dtype=str)).ne("ready_for_two_reviews").sum()
    )
    print(f"  Other statuses:            {reviewed}")
    unlinked = originals[~originals["question_id"].isin(df["original_question_id"])]
    if not unlinked.empty:
        print(f"  Originals without variants: {len(unlinked)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Join original and variant questions for Potato review."
    )
    parser.add_argument(
        "--questions",
        default=DEFAULT_QUESTIONS,
        type=Path,
        help="Path to original_questions.csv",
    )
    parser.add_argument(
        "--variants",
        default=DEFAULT_VARIANTS,
        type=Path,
        help="Path to question_variants.csv",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        type=Path,
        help="Path to the combined output CSV",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Base URL or directory for map images",
    )
    parser.add_argument(
        "--status", default=None, help="Only include variants with this review_status"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.base_url = to_raw_url(args.base_url)
    if not args.base_url.startswith(("http://", "https://")):
        print(
            f"Warning: base_url does not look like an HTTP URL: {args.base_url}\n"
            "Potato will still render it, but browsers may not load local paths.",
            file=sys.stderr,
        )

    try:
        questions = load_csv(args.questions, "Original questions CSV")
        variants = load_csv(args.variants, "Variant questions CSV")
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.status:
        variants = variants[variants["review_status"] == args.status]
        if variants.empty:
            print(f"Error: no variants with status {args.status!r}", file=sys.stderr)
            return 1

    try:
        merged = join_variants_with_originals(questions, variants)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    merged = add_image_urls(merged, args.base_url)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, index=False)

    print(f"Wrote {args.output}")
    summarise(merged, questions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
