#!/usr/bin/env python3
"""Filter prepared Map-VQA data down to questions with complete variant groups.

Reads:
    <prepared-dir>/original_questions.csv
    <prepared-dir>/variant_questions.csv

Writes:
    <prepared-dir>/incomplete_questions.txt        # audit trail, sorted qids
    <output-dir>/original_questions.csv            # default: data/03-prepared-filtered
    <output-dir>/variant_questions.csv

A question's group is complete iff:
    * exactly 3 paraphrase variants
    * exactly 3 noise variants, one each of deletion / duplication / transposition
    * at most 1 inverse_relation variant (0 allowed = not invertible)

Stdlib only; no nlp_project imports.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_NOISE_OPERATIONS = ("deletion", "duplication", "transposition")
PARAPHRASE_TYPE = "paraphrase"
NOISE_TYPE = "noise"
INVERSE_TYPE = "inverse_relation"
EXPECTED_PARAPHRASES = 3
MAX_INVERSE = 1


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames
        if not fields or any(not f.strip() for f in fields):
            raise SystemExit(f"{path}: missing or blank CSV headers")
        if len(fields) != len(set(fields)):
            raise SystemExit(f"{path}: duplicate CSV headers")
        rows: list[dict[str, str]] = []
        try:
            for row in reader:
                if None in row or None in row.values():
                    raise SystemExit(
                        f"{path}: line {reader.line_num}: row width != header"
                    )
                rows.append(row)
        except csv.Error as exc:
            raise SystemExit(f"{path}: line {reader.line_num}: invalid CSV: {exc}")
    return list(fields), rows


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields, lineterminator="\n", extrasaction="raise"
        )
        writer.writeheader()
        writer.writerows(rows)


def group_problems(variants: list[dict[str, str]]) -> list[str]:
    counts = Counter(row["perturbation_type"] for row in variants)
    noise_ops = Counter(
        row.get("noise_operation", "")
        for row in variants
        if row["perturbation_type"] == NOISE_TYPE
    )
    problems: list[str] = []
    if counts[PARAPHRASE_TYPE] != EXPECTED_PARAPHRASES:
        problems.append(
            f"paraphrases={counts[PARAPHRASE_TYPE]} (expected {EXPECTED_PARAPHRASES})"
        )
    if counts[NOISE_TYPE] != len(EXPECTED_NOISE_OPERATIONS):
        problems.append(
            f"noise={counts[NOISE_TYPE]} (expected {len(EXPECTED_NOISE_OPERATIONS)})"
        )
    for op in EXPECTED_NOISE_OPERATIONS:
        if noise_ops.get(op, 0) != 1:
            problems.append(f"noise {op}={noise_ops.get(op, 0)} (expected 1)")
    if counts[INVERSE_TYPE] > MAX_INVERSE:
        problems.append(f"inverse_relation={counts[INVERSE_TYPE]} (max {MAX_INVERSE})")
    return problems


def map_type_distribution(rows: list[dict[str, str]]) -> dict[str, int]:
    return dict(sorted(Counter(r["map_type"] for r in rows).items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=Path("data/03-prepared"),
        help="directory holding original_questions.csv / variant_questions.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="default: <prepared-dir>-filtered",
    )
    parser.add_argument(
        "--audit-file",
        type=Path,
        default=None,
        help="default: <prepared-dir>/incomplete_questions.txt",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow overwriting an existing output directory / audit file",
    )
    args = parser.parse_args(argv)

    prepared_dir: Path = args.prepared_dir
    output_dir: Path = args.output_dir or prepared_dir.with_name(
        prepared_dir.name + "-filtered"
    )
    audit_file: Path = args.audit_file or (prepared_dir / "incomplete_questions.txt")

    if not args.force and (output_dir.exists() or audit_file.exists()):
        raise SystemExit(
            f"refusing to overwrite existing output; pass --force to replace:\n"
            f"  {output_dir}\n  {audit_file}"
        )

    orig_path = prepared_dir / "original_questions.csv"
    var_path = prepared_dir / "variant_questions.csv"
    orig_fields, originals = read_csv(orig_path)
    var_fields, variants = read_csv(var_path)

    qids = [row["question_id"] for row in originals]
    if len(qids) != len(set(qids)):
        raise SystemExit(f"{orig_path}: duplicate question_id")
    if len({row["variant_id"] for row in variants}) != len(variants):
        raise SystemExit(f"{var_path}: duplicate variant_id")

    variants_by_q: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in variants:
        variants_by_q[row["original_question_id"]].append(row)

    known = set(qids)
    unknown = sorted(set(variants_by_q) - known)
    if unknown:
        raise SystemExit(
            f"{var_path}: variant rows reference unknown question_id(s): {unknown}"
        )

    incomplete: dict[str, list[str]] = {}
    for qid in qids:
        problems = group_problems(variants_by_q[qid])
        if problems:
            incomplete[qid] = problems

    kept_ids = [q for q in qids if q not in incomplete]
    kept_set = set(kept_ids)
    kept_originals = [r for r in originals if r["question_id"] in kept_set]
    kept_variants = [r for r in variants if r["original_question_id"] in kept_set]
    dropped_originals = [r for r in originals if r["question_id"] in incomplete]

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "original_questions.csv", orig_fields, kept_originals)
    write_csv(output_dir / "variant_questions.csv", var_fields, kept_variants)

    audit_file.parent.mkdir(parents=True, exist_ok=True)
    audit_file.write_text(
        "".join(f"{qid}\n" for qid in sorted(incomplete)), encoding="utf-8"
    )

    # Re-read what we just wrote and prove every kept group is complete.
    _, check_originals = read_csv(output_dir / "original_questions.csv")
    _, check_variants = read_csv(output_dir / "variant_questions.csv")
    check_by_q: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in check_variants:
        check_by_q[row["original_question_id"]].append(row)
    still_bad = {
        row["question_id"]: group_problems(check_by_q[row["question_id"]])
        for row in check_originals
        if group_problems(check_by_q[row["question_id"]])
    }
    if still_bad:
        raise SystemExit(f"verification failed, incomplete groups remain: {still_bad}")

    print(f"kept:    {len(kept_originals)} questions  ({len(kept_variants)} variants)")
    print(f"dropped: {len(incomplete)} questions")
    print(f"kept    map_type distribution: {map_type_distribution(kept_originals)}")
    print(f"dropped map_type distribution: {map_type_distribution(dropped_originals)}")
    if incomplete:
        print("excluded question_ids:")
        for qid in sorted(incomplete):
            print(f"  {qid}: {'; '.join(incomplete[qid])}")
    print(f"audit:   {audit_file}")
    print(f"output:  {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
