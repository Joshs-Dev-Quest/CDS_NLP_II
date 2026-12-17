"""Check CSV conversion using real MapVerse question and answer text."""

import ast
import csv
from pathlib import Path

import pytest

from nlp_project.data.loader import (
    load_csv_records,
    parse_original_question,
    parse_question_variant,
)
from nlp_project.data.schema import (
    AnswerType,
    InverseRelation,
    MapType,
    NoiseOperation,
    OriginalQuestion,
    PerturbationType,
    QuestionVariant,
    ReasoningClass,
)


@pytest.fixture(params=[(0, 22), (1, 58)], ids=["multi-label", "counting"])
def original_record(request):
    fixture = Path(__file__).parent / "fixtures/mapverse-original-questions.csv"
    rows = load_csv_records(fixture)
    index, source_record = request.param
    row = rows[index]
    return {
        "question_id": f"mapverse-row-{source_record}",
        "map_id": Path(row["image_name"]).stem,
        "image_path": row["image_name"],
        "map_type": row["map_type"].removeprefix("_").capitalize(),
        "question": row["question"],
        "reference_answer": row["correct_answer"],
        "answer_type": row["answer_type"],
        "reasoning_classes": ";".join(ast.literal_eval(row["question_type"])),
        "requires_legend": "false",  # Test value, not a research annotation.
    }


@pytest.fixture
def variant_record(original_record):
    # Test schema conversion without generating a research perturbation.
    return {
        "variant_id": original_record["question_id"] + ":schema-check",
        "original_question_id": original_record["question_id"],
        "question": original_record["question"],
        "reference_answer": original_record["reference_answer"],
        "perturbation_type": "paraphrase",
    }


def test_original_csv_round_trip(original_record, tmp_path):
    source = tmp_path / "originals.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=original_record)
        writer.writeheader()
        writer.writerow(original_record)

    record = load_csv_records(source)[0]
    question = parse_original_question(record)

    assert record == original_record
    assert isinstance(question, OriginalQuestion)
    assert question.question_id == record["question_id"]
    assert question.map_id == record["map_id"]
    assert question.image_path == Path(record["image_path"])
    assert question.map_type == MapType(record["map_type"])
    assert question.question == record["question"]
    assert question.reference_answer == record["reference_answer"]
    assert isinstance(question.reference_answer, str)
    assert question.answer_type == AnswerType(record["answer_type"])
    assert question.reasoning_classes == frozenset(
        ReasoningClass(label) for label in record["reasoning_classes"].split(";")
    )
    assert question.requires_legend is False


@pytest.mark.parametrize(
    "value, expected",
    [("true", True), ("false", False), (" TRUE ", True), (" FALSE ", False)],
)
def test_legend_is_parsed_explicitly(original_record, value, expected):
    original_record["requires_legend"] = value
    assert parse_original_question(original_record).requires_legend is expected


@pytest.mark.parametrize(
    "field, value",
    [
        ("requires_legend", "yes"),
        ("requires_legend", "0"),
        ("requires_legend", "1"),
        ("map_type", "_marker"),
        ("map_type", "Heatmap"),
        ("answer_type", "Free Text"),
        ("reasoning_classes", "Visual;Other"),
        ("reasoning_classes", "Positional"),
        ("reasoning_classes", "Visual;"),
        ("reasoning_classes", "['Visual']"),
    ],
)
def test_original_rejects_invalid_serialized_values(original_record, field, value):
    original_record[field] = value
    with pytest.raises(ValueError):
        parse_original_question(original_record)


def test_original_requires_all_columns(original_record):
    for field in original_record:
        incomplete = original_record.copy()
        del incomplete[field]
        with pytest.raises(ValueError, match=field):
            parse_original_question(incomplete)


@pytest.mark.parametrize("invalid", ["", " \t", None, 4, False])
def test_original_rejects_empty_or_non_string_cells(original_record, invalid):
    for field in original_record:
        record = original_record.copy()
        record[field] = invalid
        error = ValueError if isinstance(invalid, str) else TypeError
        with pytest.raises(error, match=field):
            parse_original_question(record)


def test_conversion_preserves_text_and_ignores_extra_columns(original_record):
    original_record["question"] = " " + original_record["question"] + "\n"
    original_record["reference_answer"] += " "
    original_record["annotation_note"] = ""
    before = original_record.copy()
    question = parse_original_question(original_record)
    assert question.question == original_record["question"]
    assert question.reference_answer == original_record["reference_answer"]
    assert original_record == before


@pytest.mark.parametrize(
    "condition, noise, relation",
    [
        ("paraphrase", "", ""),
        ("character_noise", "deletion", ""),
        ("character_noise", "duplication", ""),
        ("character_noise", "transposition", ""),
        ("inverse_relation", "", "north_south"),
        ("inverse_relation", "", "east_west"),
        ("inverse_relation", "", "above_below"),
        ("inverse_relation", "", "left_right"),
    ],
)
def test_variant_csv_round_trip(variant_record, tmp_path, condition, noise, relation):
    variant_record["perturbation_type"] = condition
    variant_record["noise_operation"] = noise
    variant_record["inverse_relation"] = relation
    source = tmp_path / "variants.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=variant_record)
        writer.writeheader()
        writer.writerow(variant_record)

    record = load_csv_records(source)[0]
    variant = parse_question_variant(record)

    assert record == variant_record
    assert isinstance(variant, QuestionVariant)
    assert variant.variant_id == record["variant_id"]
    assert variant.original_question_id == record["original_question_id"]
    assert variant.question == record["question"]
    assert variant.reference_answer == record["reference_answer"]
    assert variant.perturbation_type == PerturbationType(condition)
    assert variant.noise_operation == (NoiseOperation(noise) if noise else None)
    assert variant.inverse_relation == (InverseRelation(relation) if relation else None)


def test_variant_accepts_omitted_optional_columns(variant_record):
    variant = parse_question_variant(variant_record)
    assert variant.noise_operation is None
    assert variant.inverse_relation is None


def test_variant_requires_all_mandatory_columns(variant_record):
    for field in variant_record:
        incomplete = variant_record.copy()
        del incomplete[field]
        with pytest.raises(ValueError, match=field):
            parse_question_variant(incomplete)


@pytest.mark.parametrize("invalid", ["", " \t", None, 4, False])
def test_variant_rejects_empty_or_non_string_cells(variant_record, invalid):
    for field in variant_record:
        record = variant_record.copy()
        record[field] = invalid
        error = ValueError if isinstance(invalid, str) else TypeError
        with pytest.raises(error, match=field):
            parse_question_variant(record)


@pytest.mark.parametrize(
    "condition, noise, relation, field",
    [
        ("translation", "", "", "PerturbationType"),
        ("character_noise", "", "", "noise_operation"),
        ("character_noise", "insertion", "", "NoiseOperation"),
        ("inverse_relation", "", "", "inverse_relation"),
        ("inverse_relation", "", "near_far", "InverseRelation"),
        ("paraphrase", "deletion", "", "noise_operation"),
        ("paraphrase", "", "north_south", "inverse_relation"),
        ("character_noise", "deletion", "north_south", "inverse_relation"),
        ("inverse_relation", "deletion", "north_south", "noise_operation"),
    ],
)
def test_variant_enforces_condition_fields(
    variant_record, condition, noise, relation, field
):
    variant_record["perturbation_type"] = condition
    variant_record["noise_operation"] = noise
    variant_record["inverse_relation"] = relation
    with pytest.raises((TypeError, ValueError), match=field):
        parse_question_variant(variant_record)
