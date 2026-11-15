#!/usr/bin/env python3
"""Export Potato review state to CSVs without using potato.adjudication_export.

Reads per-user ``user_state.json`` files and the adjudication
``decisions.json`` file(s) directly from Potato's runtime directory. Outputs:

  data/annotations/all_questions.csv
      Every variant with its review status, per-reviewer answers, and any
      adjudication metadata (notes, error taxonomy, confidence).

  data/annotations/resolved_questions.csv
      Only variants that are out of the adjudication queue: both reviewers
      agree, or an adjudicator has decided. Safe for a pipeline test run.

  data/annotations/original_questions_to_fix.csv
      For each original question where an adjudicator rejected at least one
      variant with notes, one row per original with all adjudicator notes
      concatenated. This is the working list for the curation step.

Handles every label-storage shape Potato has used, including
``[[{"schema": "review", "name": "true"}, "true"]]``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

SCHEMA_NAME = "review"
SKIP_DIRS = {"adjudication", "annotation_output", "exports"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path,
                        default=Path("tools/potato-review/.runtime"))
    parser.add_argument("--source-variants", type=Path,
                        default=Path("data/variant_questions.csv"))
    parser.add_argument("--source-originals", type=Path,
                        default=Path("data/original_questions.csv"))
    parser.add_argument("--all-output", type=Path,
                        default=Path("data/annotations/all_questions.csv"))
    parser.add_argument("--resolved-output", type=Path,
                        default=Path("data/annotations/resolved_questions.csv"))
    parser.add_argument("--fix-output", type=Path,
                        default=Path("data/annotations/original_questions_to_fix.csv"))
    return parser.parse_args()


def extract_review_label(value: object, schema: str = SCHEMA_NAME) -> str | None:
    """Return the selected label for ``schema`` from any Potato storage shape.

    Supported forms:
      "true"
      ["true"]
      {"review": "true"}
      {"review": {"labels": {"true": true}}}
      {"labels": {"true": true}}
      {"schema": "review", "name": "true"}
      [{"schema": "review", "name": "true"}, "true"]
      [[{"schema": "review", "name": "true"}, "true"]]
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value or None
    if isinstance(value, list):
        if not value:
            return None
        # [{"schema": "review", "name": "true"}, "true"]
        if (len(value) >= 2
                and isinstance(value[0], dict)
                and value[0].get("schema") == schema):
            return extract_review_label(value[-1], schema)
        # Nested list: [[...]]
        for item in value:
            label = extract_review_label(item, schema)
            if label is not None:
                return label
        return None
    if isinstance(value, dict):
        if value.get("schema") == schema:
            name = value.get("name")
            if isinstance(name, str) and name:
                return name
            return None
        if schema in value:
            return extract_review_label(value[schema], schema)
        labels = value.get("labels")
        if isinstance(labels, dict):
            for label, selected in labels.items():
                if selected:
                    return label
        return None
    return None


def load_user_states(runtime_dir: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Return ({variant_id: {reviewer: label}}, [reviewer_names])."""
    if not runtime_dir.is_dir():
        raise FileNotFoundError(f"runtime directory not found: {runtime_dir}")
    user_files = [
        path for path in runtime_dir.rglob("user_state.json")
        if path.parent.name not in SKIP_DIRS
    ]
    if not user_files:
        raise FileNotFoundError(
            f"no user_state.json under {runtime_dir}. "
            "Point --runtime-dir at Potato's output_annotation_dir."
        )

    annotations: dict[str, dict[str, str]] = {}
    reviewers: set[str] = set()
    for user_file in user_files:
        reviewer = user_file.parent.name
        reviewers.add(reviewer)
        try:
            state = json.loads(user_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"Warning: skipping {user_file}: {exc}", file=sys.stderr)
            continue
        mapping = state.get("instance_id_to_label_to_value") or {}
        for variant_id, labels in mapping.items():
            label = extract_review_label(labels)
            if label is None:
                continue
            annotations.setdefault(variant_id, {})[reviewer] = label
    return annotations, sorted(reviewers)


def load_adjudications(runtime_dir: Path) -> dict[str, dict]:
    """Return {variant_id: decision_dict} from all decisions.json files."""
    decisions_files = list(runtime_dir.rglob("decisions.json"))
    if not decisions_files:
        return {}
    result: dict[str, dict] = {}
    for decisions_file in decisions_files:
        try:
            payload = json.loads(decisions_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"Warning: skipping {decisions_file}: {exc}", file=sys.stderr)
            continue
        for decision in payload.get("decisions") or []:
            instance_id = decision.get("instance_id")
            if not instance_id:
                continue
            label = extract_review_label(decision.get("label_decisions") or {})
            result[instance_id] = {
                "label": label or "",
                "adjudicator": decision.get("adjudicator_id", ""),
                "confidence": decision.get("confidence", ""),
                "error_taxonomy": ";".join(decision.get("error_taxonomy") or []),
                "notes": (decision.get("notes") or "").strip(),
                "guideline_update_flag": decision.get("guideline_update_flag", False),
                "guideline_update_notes": (decision.get("guideline_update_notes") or "").strip(),
            }
    return result


def classify(reviews: dict[str, str], decision: dict | None) -> tuple[str, str]:
    if not reviews:
        return "no_annotations", ""
    if len(reviews) < 2:
        return "incomplete", ""
    labels = set(reviews.values())
    if len(labels) == 1:
        label = labels.pop()
        return f"unanimous_{label}", label
    if decision and decision.get("label"):
        return "adjudicated", decision["label"]
    return "in_adjudication", ""


def load_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{name} not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def build_rows(variants: pd.DataFrame, originals: pd.DataFrame,
               annotations: dict[str, dict[str, str]],
               decisions: dict[str, dict]) -> pd.DataFrame:
    originals_by_id = originals.set_index("question_id").to_dict(orient="index")
    rows = []
    for record in variants.to_dict(orient="records"):
        variant_id = record["variant_id"]
        original_id = record.get("original_question_id", "")
        original = originals_by_id.get(original_id, {})
        reviews = annotations.get(variant_id, {})
        decision = decisions.get(variant_id)
        status, final_label = classify(reviews, decision)

        reviewer_names = sorted(reviews)
        pipeline_ready = (
            status == "unanimous_true"
            or (status == "adjudicated" and final_label == "true")
        )
        rows.append({
            "variant_id": variant_id,
            "original_question_id": original_id,
            "perturbation_type": record.get("perturbation_type", ""),
            "question": record.get("question", ""),
            "reference_answer": record.get("reference_answer", ""),
            "original_question": original.get("question", ""),
            "original_reference_answer": original.get("reference_answer", ""),
            "map_id": original.get("map_id", ""),
            "map_type": original.get("map_type", ""),
            "image_path": original.get("image_path", ""),
            "reasoning_classes": original.get("reasoning_classes", ""),
            "requires_legend": original.get("requires_legend", ""),
            "review_status": status,
            "final_label": final_label,
            "pipeline_ready": pipeline_ready,
            "reviewer_1_name": reviewer_names[0] if len(reviewer_names) > 0 else "",
            "reviewer_1_label": reviews.get(reviewer_names[0], "") if len(reviewer_names) > 0 else "",
            "reviewer_2_name": reviewer_names[1] if len(reviewer_names) > 1 else "",
            "reviewer_2_label": reviews.get(reviewer_names[1], "") if len(reviewer_names) > 1 else "",
            "adjudicator": decision["adjudicator"] if decision else "",
            "confidence": decision["confidence"] if decision else "",
            "error_taxonomy": decision["error_taxonomy"] if decision else "",
            "notes": decision["notes"] if decision else "",
            "guideline_update_flag": decision["guideline_update_flag"] if decision else "",
            "guideline_update_notes": decision["guideline_update_notes"] if decision else "",
        })
    return pd.DataFrame(rows)


def build_fix_rows(resolved: pd.DataFrame) -> pd.DataFrame:
    rejected = resolved[resolved["final_label"] == "false"]
    if rejected.empty:
        return pd.DataFrame()
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in rejected.to_dict(orient="records"):
        grouped[record["original_question_id"]].append(record)

    rows = []
    for original_id, records in sorted(grouped.items()):
        first = records[0]
        notes = [r["notes"] for r in records if r["notes"]]
        unique_notes = list(dict.fromkeys(notes))
        error_tax: set[str] = set()
        for r in records:
            if r["error_taxonomy"]:
                error_tax.update(r["error_taxonomy"].split(";"))
        rows.append({
            "original_question_id": original_id,
            "original_question": first["original_question"],
            "original_reference_answer": first["original_reference_answer"],
            "map_id": first["map_id"],
            "map_type": first["map_type"],
            "image_path": first["image_path"],
            "rejected_variant_count": len(records),
            "rejected_variant_ids": ";".join(r["variant_id"] for r in records),
            "perturbation_types": ";".join(sorted({r["perturbation_type"] for r in records})),
            "error_taxonomy": ";".join(sorted(error_tax)),
            "notes": " | ".join(unique_notes),
            "guideline_update_notes": first["guideline_update_notes"],
        })
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, reviewers: list[str]) -> None:
    counts = Counter(df["review_status"])
    print("Review status:")
    for status in ("unanimous_true", "unanimous_false", "adjudicated",
                   "in_adjudication", "incomplete", "no_annotations"):
        print(f"  {status:<20} {counts.get(status, 0)}")
    print(f"  {'total':<20} {len(df)}")
    print(f"  {'pipeline_ready':<20} {int(df['pipeline_ready'].sum())}")
    print(f"Reviewers found: {', '.join(reviewers) or '(none)'}")


def main() -> int:
    args = parse_args()
    try:
        annotations, reviewers = load_user_states(args.runtime_dir)
        decisions = load_adjudications(args.runtime_dir)
        variants = load_csv(args.source_variants, "source variant CSV")
        originals = load_csv(args.source_originals, "source original CSV")
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if len(reviewers) < 2:
        print(
            f"Warning: only {len(reviewers)} reviewer state(s) found. "
            "Variants reviewed by a single account will be marked 'incomplete'.",
            file=sys.stderr,
        )

    df = build_rows(variants, originals, annotations, decisions)

    args.all_output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.all_output, index=False)
    print(f"Wrote {args.all_output} ({len(df)} rows)")

    resolved = df[df["review_status"].isin(
        {"unanimous_true", "unanimous_false", "adjudicated"}
    )]
    resolved.to_csv(args.resolved_output, index=False)
    print(f"Wrote {args.resolved_output} ({len(resolved)} rows)")

    fix_df = build_fix_rows(resolved)
    if not fix_df.empty:
        fix_df.to_csv(args.fix_output, index=False)
        print(f"Wrote {args.fix_output} ({len(fix_df)} original questions)")

    print()
    summarise(df, reviewers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())