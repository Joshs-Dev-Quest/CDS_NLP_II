"""Review export conversion never loads models or decodes images."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from test_dataset_loading import dataset_files as _dataset_files, write_csv
from nlp_project.data.loader import load_csv_records, load_dataset
from nlp_project.data.review_import import import_reviews


@pytest.fixture
def exports(tmp_path):
    files = _dataset_files.__wrapped__(tmp_path)
    originals = load_csv_records(files["questions"])
    variants = load_csv_records(files["variants"])
    reviews = []
    by_id = {q["question_id"]: q for q in originals}
    for variant in variants:
        original = by_id[variant["original_question_id"]]
        reviews.append(
            {
                **variant,
                "original_question": original["question"],
                "original_reference_answer": original["reference_answer"],
                **{
                    key: original[key]
                    for key in ("map_id", "map_type", "image_path", "reasoning_classes")
                },
                "requires_legend": "0",
                "pipeline_ready": "True",
                "final_label": "true",
            }
        )
    path = tmp_path / "resolved.csv"
    write_csv(path, reviews, reviews[0].keys())
    return files, path, reviews


def convert(exports, tmp_path, **kwargs):
    files, path, reviews = exports
    return import_reviews(
        resolved_csv=path,
        originals_csv=files["questions"],
        variants_csv=files["variants"],
        image_dir=files["images"],
        output_dir=tmp_path / "out",
        **kwargs,
    )


def test_import_roundtrips_and_preserves_reviewed_text(exports, tmp_path):
    _, path, reviews = exports
    reviews[0]["question"] = "A reviewed correction?"
    write_csv(path, reviews, reviews[0].keys())
    before = path.read_bytes()
    report = convert(exports, tmp_path)
    dataset = load_dataset(
        tmp_path / "out/original_questions.csv",
        tmp_path / "out/question_variants.csv",
        exports[0]["images"],
    )
    assert report["original_count"] == 2
    assert report["approved_variant_count"] == 2
    assert all(q.requires_legend is False for q in dataset.questions)
    assert (
        dataset.variants_by_question[reviews[0]["original_question_id"]][0].question
        == "A reviewed correction?"
    )
    assert path.read_bytes() == before
    assert json.loads((tmp_path / "out/import-report.json").read_text()) == report


def test_unapproved_rows_and_flagged_originals_are_excluded(exports, tmp_path):
    _, path, reviews = exports
    reviews[0]["pipeline_ready"] = "False"
    write_csv(path, reviews, reviews[0].keys())
    report = convert(exports, tmp_path, approved_only=True)
    assert report["original_count"] == 1
    assert report["skipped_unapproved"] == 1
    reviews[0]["pipeline_ready"] = "True"
    write_csv(path, reviews, reviews[0].keys())
    exclusion = tmp_path / "fix.csv"
    write_csv(
        exclusion,
        [{"original_question_id": reviews[0]["original_question_id"]}],
        ["original_question_id"],
    )
    report = import_reviews(
        resolved_csv=path,
        originals_csv=exports[0]["questions"],
        variants_csv=exports[0]["variants"],
        image_dir=exports[0]["images"],
        output_dir=tmp_path / "filtered",
        exclude_originals_csv=exclusion,
    )
    assert report["original_count"] == 1
    assert report["skipped_excluded_variants"] == 1


@pytest.mark.parametrize(
    "field,value", [("final_label", "false"), ("pipeline_ready", "false")]
)
def test_both_approval_flags_are_required(exports, tmp_path, field, value):
    _, path, reviews = exports
    reviews[0][field] = value
    write_csv(path, reviews, reviews[0].keys())
    assert convert(exports, tmp_path, approved_only=True)["approved_variant_count"] == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("variant_id", "unknown"),
        ("image_path", "missing.png"),
        ("perturbation_type", "character_noise"),
        ("requires_legend", "maybe"),
    ],
)
def test_invalid_exports_fail_before_writing(exports, tmp_path, field, value):
    _, path, reviews = exports
    reviews[0][field] = value
    write_csv(path, reviews, reviews[0].keys())
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        convert(exports, tmp_path)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "condition,field,value",
    [
        ("character_noise", "noise_operation", "deletion"),
        ("inverse_relation", "inverse_relation", "north_south"),
    ],
)
def test_operation_metadata_is_restored_from_source(
    exports, tmp_path, condition, field, value
):
    files, path, reviews = exports
    variants = load_csv_records(files["variants"])
    variants[0]["perturbation_type"] = condition
    variants[0][field] = value
    reviews[0]["perturbation_type"] = condition
    write_csv(files["variants"], variants, [*variants[0].keys()])
    write_csv(path, reviews, reviews[0].keys())
    convert(exports, tmp_path)
    result = load_csv_records(tmp_path / "out/question_variants.csv")
    assert result[0][field] == value


def test_default_keeps_all_rows_regardless_of_review_flags(exports, tmp_path):
    _, path, reviews = exports
    reviews[0]["pipeline_ready"] = "False"
    reviews[0]["final_label"] = "false"
    reviews[1]["pipeline_ready"] = ""
    reviews[1]["final_label"] = ""
    write_csv(path, reviews, reviews[0].keys())
    report = convert(exports, tmp_path)
    assert report["input_variant_count"] == report["variant_count"] == 2
    assert report["approved_variant_count"] == 0
    assert report["skipped_unapproved"] == 0
    assert report["approved_only"] is False
    result = load_csv_records(tmp_path / "out/question_variants.csv")
    assert [row["variant_id"] for row in result] == [
        row["variant_id"] for row in reviews
    ]


def test_export_original_text_and_references_are_preserved(exports, tmp_path):
    _, path, reviews = exports
    reviews[0]["original_question"] = "Corrected original question?"
    reviews[0]["original_reference_answer"] = "Corrected original reference"
    reviews[0]["reference_answer"] = "Variant reference as supplied"
    write_csv(path, reviews, reviews[0].keys())
    convert(exports, tmp_path)
    original = load_csv_records(tmp_path / "out/original_questions.csv")[0]
    variant = load_csv_records(tmp_path / "out/question_variants.csv")[0]
    assert original["question"] == "Corrected original question?"
    assert original["reference_answer"] == "Corrected original reference"
    assert variant["reference_answer"] == "Variant reference as supplied"


def test_invalid_approval_flag_is_checked_only_for_requested_filter(exports, tmp_path):
    _, path, reviews = exports
    reviews[0]["pipeline_ready"] = "maybe"
    write_csv(path, reviews, reviews[0].keys())
    with pytest.raises(ValueError, match="pipeline_ready"):
        convert(exports, tmp_path, approved_only=True)


# def test_cli_conversion_creates_loader_compatible_files(exports, tmp_path):
#     files, path, reviews = exports
#     script = Path(__file__).resolve().parents[1] / "scripts/data/import_reviewed.py"
#     output = tmp_path / "cli-output"
#     result = subprocess.run(
#         [
#             sys.executable,
#             str(script),
#             "--resolved-csv",
#             str(path),
#             "--originals-csv",
#             str(files["questions"]),
#             "--variants-csv",
#             str(files["variants"]),
#             "--image-dir",
#             str(files["images"]),
#             "--output-dir",
#             str(output),
#         ],
#         capture_output=True,
#         text=True,
#         timeout=10,
#     )
#     assert result.returncode == 0, result.stderr
#     assert json.loads(result.stdout)["variant_count"] == len(reviews)
#     dataset = load_dataset(
#         output / "original_questions.csv",
#         output / "question_variants.csv",
#         files["images"],
#     )
#     assert len(dataset.questions) == 2


def test_source_variant_may_omit_unused_trailing_cells(exports, tmp_path):
    files, _, _ = exports
    variants = load_csv_records(files["variants"])
    fields = [
        "variant_id",
        "original_question_id",
        "question",
        "reference_answer",
        "perturbation_type",
        "noise_operation",
        "inverse_relation",
    ]
    import csv

    with files["variants"].open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            fields + ["source_word_index", "character_index", "original_word"]
        )
        for variant in variants:
            # This reproduces the short final source row; metadata stays intact.
            writer.writerow([variant.get(field, "") for field in fields])
    original_bytes = files["variants"].read_bytes()
    report = convert(exports, tmp_path)
    assert report["variant_count"] == len(variants)
    assert files["variants"].read_bytes() == original_bytes
    assert len(load_csv_records(tmp_path / "out/question_variants.csv")) == len(
        variants
    )


@pytest.mark.parametrize(
    "problem", ["missing_metadata", "extra_cells", "duplicate_header"]
)
def test_source_metadata_corruption_is_still_rejected(exports, tmp_path, problem):
    files, _, _ = exports
    import csv

    fields = [
        "variant_id",
        "original_question_id",
        "perturbation_type",
        "noise_operation",
        "inverse_relation",
    ]
    with files["variants"].open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            fields + (["variant_id"] if problem == "duplicate_header" else [])
        )
        row = ["example", "q1", "paraphrase", "", ""]
        writer.writerow(
            row[:-1]
            if problem == "missing_metadata"
            else row + ["extra"]
            if problem == "extra_cells"
            else row
        )
    with pytest.raises(ValueError):
        convert(exports, tmp_path)
    assert not (tmp_path / "out").exists()
