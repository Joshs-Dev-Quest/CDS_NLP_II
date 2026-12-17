"""Prepare complete, approved review groups for experiment runs."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from nlp_project.workflow_cli import (
    add_workflow_argument,
    selected_config,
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

EXPECTED_NOISE_OPERATIONS = ("deletion", "duplication", "transposition")


def read_csv(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not reader.fieldnames or len(reader.fieldnames) != len(
            set(reader.fieldnames)
        ):
            raise ValueError(f"{path}: missing or duplicate CSV headers")

        rows = []
        for row in reader:
            if None in row:
                raise ValueError(f"{path}: line {reader.line_num}: extra CSV cells")
            if any(value is None for value in row.values()):
                raise ValueError(f"{path}: line {reader.line_num}: missing CSV cells")
            rows.append(row)
    return rows


def index_unique(rows, key, path):
    result = {}
    for row in rows:
        value = row.get(key, "")
        if not value or value in result:
            raise ValueError(f"{path}: missing or duplicate {key}: {value!r}")
        result[value] = row
    return result


def is_true(value, field):
    value = value.strip().lower()
    if value not in {"true", "false", "1", "0"}:
        raise ValueError(f"{field} must be true/false or 1/0, got {value!r}")
    return value in {"true", "1"}


def normalise_boolean(value, field):
    return "true" if is_true(value, field) else "false"


def write_csv(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_workflow_argument(parser)
    parser.add_argument("--resolved-csv", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)

    try:
        config = selected_config(args)
        resolved_path = Path(args.resolved_csv or config.paths.review_csv)
        combined_path = resolved_path.with_name("review_combined.csv")
        output_dir = (
            Path(args.output_dir)
            if args.output_dir
            else Path(config.paths.prepared_data)
        )

        resolved = read_csv(resolved_path)
        combined = read_csv(combined_path)
        combined_by_id = index_unique(combined, "variant_id", combined_path)
        source_path = Path(config.paths.source_originals_csv)
        source_by_id = index_unique(read_csv(source_path), "question_id", source_path)

        # The resolved export supplies adjudication results; the combined
        # review export supplies noise_operation and inverse_relation.
        present_noise_operations = {
            row.get("noise_operation", "")
            for row in combined
            if row.get("perturbation_type") == "character_noise"
        }
        missing_noise_operations = [
            op for op in EXPECTED_NOISE_OPERATIONS if op not in present_noise_operations
        ]
        if missing_noise_operations:
            raise ValueError(
                f"{combined_path}: review_combined.csv is missing expected noise "
                f"operation(s) {missing_noise_operations}; refusing to weaken the "
                "group-completeness requirement"
            )
        noise_operations = list(EXPECTED_NOISE_OPERATIONS)

        # Seed every question from the combined file so questions with no
        # approved resolved variants are still reported as excluded.
        question_ids = {row["original_question_id"] for row in combined}
        selected_by_question = defaultdict(list)
        unapproved_by_question = Counter()

        for row in resolved:
            variant_id = row["variant_id"]
            original_id = row["original_question_id"]
            metadata = combined_by_id.get(variant_id)
            if metadata is None:
                raise ValueError(
                    f"resolved variant is missing from review_combined.csv: {variant_id}"
                )
            if metadata["original_question_id"] != original_id:
                raise ValueError(f"variant/question mismatch: {variant_id}")
            if metadata["perturbation_type"] != row["perturbation_type"]:
                raise ValueError(f"variant type mismatch: {variant_id}")

            ready = is_true(row["pipeline_ready"], "pipeline_ready")
            accepted = is_true(row["final_label"], "final_label")
            if ready and accepted:
                selected_by_question[original_id].append(row)
            else:
                unapproved_by_question[original_id] += 1

        exclusions = {}
        for question_id in sorted(question_ids):
            rows = selected_by_question[question_id]
            counts = Counter(row["perturbation_type"] for row in rows)
            noise_counts = Counter(
                combined_by_id[row["variant_id"]].get("noise_operation", "")
                for row in rows
                if row["perturbation_type"] == "character_noise"
            )
            inverse_count = counts["inverse_relation"]
            problems = []

            if counts["paraphrase"] != 3:
                problems.append(f"paraphrases={counts['paraphrase']} (expected 3)")
            for operation in noise_operations:
                if noise_counts[operation] != 1:
                    problems.append(
                        f"noise {operation}={noise_counts[operation]} (expected 1)"
                    )
            if inverse_count > 1:
                problems.append(f"inverse_relation={inverse_count} (maximum 1)")

            if problems:
                if unapproved_by_question[question_id]:
                    problems.append(
                        f"unapproved variants={unapproved_by_question[question_id]}"
                    )
                exclusions[question_id] = "; ".join(problems)

        for question_id, reason in sorted(exclusions.items()):
            print(f"Excluded question_id={question_id}: {reason}")

        included_ids = question_ids - set(exclusions)
        original_rows = []
        variant_rows = []
        reference_mismatches = set()

        for question_id in sorted(included_ids):
            rows = selected_by_question[question_id]
            first = rows[0]

            original_answer = first["original_reference_answer"]
            original_rows.append(
                {
                    "question_id": question_id,
                    "map_id": first["map_id"],
                    "image_path": first["image_path"],
                    "map_type": first["map_type"],
                    "question": first["original_question"],
                    "reference_answer": original_answer,
                    "answer_type": source_by_id[question_id]["answer_type"],
                    "reasoning_classes": first.get("reasoning_classes", ""),
                    "requires_legend": normalise_boolean(
                        first["requires_legend"], "requires_legend"
                    ),
                }
            )

            for row in rows:
                metadata = combined_by_id[row["variant_id"]]
                kind = row["perturbation_type"]
                if (
                    kind in {"paraphrase", "character_noise"}
                    and row["reference_answer"] != original_answer
                ):
                    reference_mismatches.add(question_id)

                variant_rows.append(
                    {
                        "variant_id": row["variant_id"],
                        "original_question_id": question_id,
                        "question": row["question"],
                        "reference_answer": row["reference_answer"],
                        "perturbation_type": kind,
                        "noise_operation": metadata.get("noise_operation", ""),
                        "inverse_relation": metadata.get("inverse_relation", ""),
                    }
                )

        if reference_mismatches:
            print(
                json.dumps(
                    {"reference_answer_mismatches": sorted(reference_mismatches)},
                    indent=2,
                )
            )
            raise ValueError(
                "reference_answer differs from the original for question_id(s): "
                + ", ".join(sorted(reference_mismatches))
            )

        # A final guard: anything that passed filtering must satisfy every
        # required group count.
        final_ids = {row["question_id"] for row in original_rows}
        if final_ids & set(exclusions):
            raise ValueError(
                "incomplete groups remain after filtering for question_id(s): "
                + ", ".join(sorted(final_ids & set(exclusions)))
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(output_dir / "original_questions.csv", ORIGINAL_FIELDS, original_rows)
        write_csv(output_dir / "variant_questions.csv", VARIANT_FIELDS, variant_rows)

        # Re-read what we just wrote and prove every kept group is complete.
        written_originals = read_csv(output_dir / "original_questions.csv")
        written_variants = read_csv(output_dir / "variant_questions.csv")
        written_by_q: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in written_variants:
            written_by_q[row["original_question_id"]].append(row)

        incomplete_written: dict[str, list[str]] = {}
        for row in written_originals:
            qid = row["question_id"]
            vrows = written_by_q[qid]
            counts = Counter(r["perturbation_type"] for r in vrows)
            noise_counts = Counter(
                r["noise_operation"]
                for r in vrows
                if r["perturbation_type"] == "character_noise"
            )
            problems = []
            if counts["paraphrase"] != 3:
                problems.append(f"paraphrases={counts['paraphrase']}")
            for op in EXPECTED_NOISE_OPERATIONS:
                if noise_counts[op] != 1:
                    problems.append(f"noise {op}={noise_counts[op]}")
            if counts["inverse_relation"] > 1:
                problems.append(f"inverse_relation={counts['inverse_relation']}")
            if problems:
                incomplete_written[qid] = problems

        if incomplete_written:
            raise ValueError(
                "written output still has incomplete groups: "
                + json.dumps(incomplete_written, sort_keys=True)
            )

        map_type_counts = Counter(row["map_type"] for row in original_rows)
        report = {
            "total_original_questions": len(original_rows),
            "count_per_map_type": dict(sorted(map_type_counts.items())),
            "paraphrase_variants_per_question": {
                question_id: 3 for question_id in sorted(final_ids)
            },
            "noise_variants_per_question_by_operation": {
                question_id: {operation: 1 for operation in noise_operations}
                for question_id in sorted(final_ids)
            },
            "inverse_relation_variants_per_question": {
                question_id: sum(
                    row["original_question_id"] == question_id
                    and row["perturbation_type"] == "inverse_relation"
                    for row in variant_rows
                )
                for question_id in sorted(final_ids)
            },
            "reference_answer_mismatches": [],
            "excluded_questions": exclusions,
            "unapproved_variant_count": sum(unapproved_by_question.values()),
        }

        (output_dir / "import-report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2))

    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.error(str(error))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
