"""Convert export rows into inference CSVs without filtering unless requested."""

import csv
import json
from pathlib import Path

from nlp_project.data.loader import (
    load_csv_records,
    parse_original_question,
    parse_question_variant,
    group_variants_by_question,
    resolve_image_path,
)

ORIGINAL_FIELDS = (
    "question_id",
    "map_id",
    "image_path",
    "map_type",
    "question",
    "reference_answer",
    "answer_type",
    "reasoning_classes",
    "requires_legend",
)
VARIANT_FIELDS = (
    "variant_id",
    "original_question_id",
    "question",
    "reference_answer",
    "perturbation_type",
    "noise_operation",
    "inverse_relation",
)


def _boolean(value, field):
    value = value.strip().lower()
    if value not in {"true", "false", "1", "0"}:
        raise ValueError(f"{field} must be true/false or 1/0")
    return value in {"true", "1"}


def _indexed(records, key):
    indexed = {}
    for row in records:
        identity = row.get(key, "")
        if not identity or identity in indexed:
            raise ValueError(f"missing or duplicate {key}: {identity!r}")
        indexed[identity] = row
    return indexed


def _load_variant_metadata(path):
    """Allow omitted trailing annotations, never omitted lookup metadata.

    Source exports can omit empty edit-position/reviewer cells at the end of
    a row. Those cells are not used for inference. Keep the general dataset CSV
    reader strict; this tolerance applies only to the source metadata lookup.
    """
    source = Path(path)
    fields = (
        "variant_id",
        "original_question_id",
        "perturbation_type",
        "noise_operation",
        "inverse_relation",
    )
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        try:
            columns = reader.fieldnames
            if (
                not columns
                or any(not name.strip() for name in columns)
                or len(columns) != len(set(columns))
            ):
                raise ValueError(f"{source}: invalid or duplicate CSV headers")
            if not set(fields[:3]) <= set(columns):
                raise ValueError(f"{source}: missing variant metadata columns")
            records = []
            for row in reader:
                if None in row:
                    raise ValueError(
                        f"{source}: line {reader.line_num}: extra CSV cells"
                    )
                missing = [
                    field for field in fields if field in columns and row[field] is None
                ]
                if missing:
                    raise ValueError(
                        f"{source}: line {reader.line_num}: missing metadata cells: {', '.join(missing)}"
                    )
                records.append({field: row.get(field, "") for field in fields})
        except csv.Error as error:
            raise ValueError(
                f"{source}: line {reader.line_num}: invalid CSV: {error}"
            ) from error
    return records


def import_reviews(
    *,
    resolved_csv,
    originals_csv,
    variants_csv,
    image_dir,
    output_dir,
    exclude_originals_csv=None,
    approved_only=False,
):
    originals = _indexed(load_csv_records(originals_csv), "question_id")
    variants = _indexed(_load_variant_metadata(variants_csv), "variant_id")
    reviews = load_csv_records(resolved_csv)
    _indexed(reviews, "variant_id")
    excluded = set()
    if exclude_originals_csv is not None:
        excluded = set(
            _indexed(load_csv_records(exclude_originals_csv), "original_question_id")
        )
    selected_originals = {}
    selected_variants = []
    skipped_unapproved = skipped_excluded = 0
    approved_count = 0
    for review in reviews:
        if approved_only:
            ready = _boolean(review["pipeline_ready"], "pipeline_ready")
            label = review["final_label"].strip()
            accepted = _boolean(label, "final_label") if label else False
            if not ready or not accepted:
                skipped_unapproved += 1
                continue
        original_id = review["original_question_id"]
        if original_id in excluded:
            skipped_excluded += 1
            continue
        if original_id not in originals or review["variant_id"] not in variants:
            raise ValueError(
                f"review references missing source metadata: {review['variant_id']}"
            )
        original = originals[original_id]
        variant = variants[review["variant_id"]]
        if (
            variant["original_question_id"] != original_id
            or variant["perturbation_type"] != review["perturbation_type"]
        ):
            raise ValueError(f"review/source identity mismatch: {review['variant_id']}")
        row = {key: original[key] for key in ORIGINAL_FIELDS}
        # The supplied export is authoritative for its texts and annotations.
        row.update(
            {
                key: review[key]
                for key in ("map_id", "map_type", "image_path", "reasoning_classes")
            }
        )
        row["question"] = review["original_question"]
        row["reference_answer"] = review["original_reference_answer"]
        if review.get("answer_type", "").strip():
            row["answer_type"] = review["answer_type"]
        row["requires_legend"] = str(
            _boolean(review["requires_legend"], "requires_legend")
        ).lower()
        if original_id in selected_originals and row != selected_originals[original_id]:
            raise ValueError(f"conflicting reviewed original metadata: {original_id}")
        selected_originals[original_id] = row
        approved_count += int(
            review.get("pipeline_ready", "").strip().lower() in {"true", "1"}
            and review.get("final_label", "").strip().lower() in {"true", "1"}
        )
        selected_variants.append(
            {
                "variant_id": review["variant_id"],
                "original_question_id": original_id,
                "question": review["question"],
                "reference_answer": review["reference_answer"],
                "perturbation_type": review["perturbation_type"],
                "noise_operation": variant.get("noise_operation", ""),
                "inverse_relation": variant.get("inverse_relation", ""),
            }
        )
    if not selected_variants:
        raise ValueError("no variants remain for conversion")
    # Retain source original order; review order is retained within variant groups.
    original_rows = [
        selected_originals[key] for key in originals if key in selected_originals
    ]
    parsed_originals = [parse_original_question(row) for row in original_rows]
    parsed_variants = [parse_question_variant(row) for row in selected_variants]
    group_variants_by_question(parsed_originals, parsed_variants)
    for original in parsed_originals:
        resolve_image_path(original.image_path, image_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows, fields in (
        ("original_questions.csv", original_rows, ORIGINAL_FIELDS),
        ("question_variants.csv", selected_variants, VARIANT_FIELDS),
    ):
        with (output / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    report = {
        "original_count": len(original_rows),
        "input_variant_count": len(reviews),
        "variant_count": len(selected_variants),
        "approved_variant_count": approved_count,
        "approved_only": approved_only,
        "skipped_unapproved": skipped_unapproved,
        "skipped_excluded_variants": skipped_excluded,
        "excluded_original_ids": sorted(excluded),
        "source_files": {
            "resolved": str(Path(resolved_csv).resolve()),
            "originals": str(Path(originals_csv).resolve()),
            "variants": str(Path(variants_csv).resolve()),
        },
        "note": "All supplied rows are retained unless filtering/exclusions are explicitly requested. Metadata lookup and input-format validation do not certify research completeness.",
    }
    (output / "import-report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
