"""Validate schema boundaries using real MapVerse question and answer text."""

import ast
import csv
from pathlib import Path

import pytest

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
def original_fields(request):
    fixture = Path(__file__).parent / "fixtures/mapverse-original-questions.csv"
    with fixture.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index, source_record = request.param
    row = rows[index]
    return {
        "question_id": f"mapverse-row-{source_record}",
        "map_id": Path(row["image_name"]).stem,
        "image_path": Path(row["image_name"]),
        "map_type": MapType(row["map_type"].removeprefix("_").capitalize()),
        "question": row["question"],
        "reference_answer": row["correct_answer"],
        "answer_type": AnswerType(row["answer_type"]),
        "reasoning_classes": frozenset(
            ReasoningClass(label) for label in ast.literal_eval(row["question_type"])
        ),
        "requires_legend": False,  # Test parameter, not a research annotation.
    }


@pytest.fixture
def variant_fields(original_fields):
    # Reuse source text to test fields, without generating a research variant.
    return {
        "variant_id": f"{original_fields['question_id']}:schema-check",
        "original_question_id": original_fields["question_id"],
        "question": original_fields["question"],
        "reference_answer": original_fields["reference_answer"],
        "perturbation_type": PerturbationType.PARAPHRASE,
    }


@pytest.mark.parametrize("requires_legend", [False, True])
def test_original_preserves_values(original_fields, requires_legend):
    original_fields["requires_legend"] = requires_legend
    original = OriginalQuestion(**original_fields)
    assert original.reference_answer == original_fields["reference_answer"]
    assert original.reasoning_classes == original_fields["reasoning_classes"]
    assert original.requires_legend is requires_legend


def test_original_requires_all_fields(original_fields):
    for field in original_fields:
        incomplete = original_fields.copy()
        del incomplete[field]
        with pytest.raises(TypeError, match=field):
            OriginalQuestion(**incomplete)


def test_variant_requires_all_fields(variant_fields):
    for field in variant_fields:
        incomplete = variant_fields.copy()
        del incomplete[field]
        with pytest.raises(TypeError, match=field):
            QuestionVariant(**incomplete)


@pytest.mark.parametrize("invalid", ["", " \t\n", None, 4, [], False])
def test_original_requires_non_empty_text(original_fields, invalid):
    for field in ("question_id", "map_id", "question", "reference_answer"):
        values = original_fields.copy()
        values[field] = invalid
        expected_error = ValueError if isinstance(invalid, str) else TypeError
        with pytest.raises(expected_error, match=field):
            OriginalQuestion(**values)


@pytest.mark.parametrize("invalid", ["", " \t\n", None, 4, [], False])
def test_variant_requires_non_empty_text(variant_fields, invalid):
    for field in ("variant_id", "original_question_id", "question", "reference_answer"):
        values = variant_fields.copy()
        values[field] = invalid
        expected_error = ValueError if isinstance(invalid, str) else TypeError
        with pytest.raises(expected_error, match=field):
            QuestionVariant(**values)


@pytest.mark.parametrize(
    "field, invalid",
    [
        ("image_path", "3.png"),
        ("image_path", None),
        ("map_type", MapType.MARKER.value),
        ("answer_type", AnswerType.COUNTING.value),
        ("reasoning_classes", [ReasoningClass.VISUAL]),
        ("reasoning_classes", {ReasoningClass.VISUAL}),
        ("reasoning_classes", None),
        ("reasoning_classes", frozenset({"Visual"})),
        ("reasoning_classes", frozenset({ReasoningClass.VISUAL, None})),
        ("requires_legend", "false"),
        ("requires_legend", "true"),
        ("requires_legend", 0),
        ("requires_legend", 1),
        ("requires_legend", None),
    ],
)
def test_original_rejects_incorrect_python_types(original_fields, field, invalid):
    original_fields[field] = invalid
    with pytest.raises(TypeError, match=field):
        OriginalQuestion(**original_fields)


def test_original_requires_at_least_one_reasoning_class(original_fields):
    original_fields["reasoning_classes"] = frozenset()
    with pytest.raises(ValueError, match="reasoning_classes"):
        OriginalQuestion(**original_fields)


@pytest.mark.parametrize("invalid", ["paraphrase", None, 1])
def test_variant_requires_perturbation_enum(variant_fields, invalid):
    variant_fields["perturbation_type"] = invalid
    with pytest.raises(TypeError, match="perturbation_type"):
        QuestionVariant(**variant_fields)


@pytest.mark.parametrize("invalid", [None, "deletion", False])
def test_noise_requires_operation_enum(variant_fields, invalid):
    variant_fields["perturbation_type"] = PerturbationType.CHARACTER_NOISE
    variant_fields["noise_operation"] = invalid
    with pytest.raises(TypeError, match="noise_operation"):
        QuestionVariant(**variant_fields)


@pytest.mark.parametrize("invalid", [None, "north_south", False])
def test_inversion_requires_relation_enum(variant_fields, invalid):
    variant_fields["perturbation_type"] = PerturbationType.INVERSE_RELATION
    variant_fields["inverse_relation"] = invalid
    with pytest.raises(TypeError, match="inverse_relation"):
        QuestionVariant(**variant_fields)


@pytest.mark.parametrize("operation", list(NoiseOperation))
def test_noise_accepts_operation_enum(variant_fields, operation):
    variant_fields["perturbation_type"] = PerturbationType.CHARACTER_NOISE
    variant = QuestionVariant(**variant_fields, noise_operation=operation)
    assert variant.noise_operation is operation
    with pytest.raises(ValueError, match="inverse_relation"):
        QuestionVariant(
            **variant_fields,
            noise_operation=operation,
            inverse_relation=InverseRelation.NORTH_SOUTH,
        )


@pytest.mark.parametrize("relation", list(InverseRelation))
def test_inversion_accepts_relation_enum(variant_fields, relation):
    variant_fields["perturbation_type"] = PerturbationType.INVERSE_RELATION
    variant = QuestionVariant(**variant_fields, inverse_relation=relation)
    assert variant.inverse_relation is relation
    with pytest.raises(ValueError, match="noise_operation"):
        QuestionVariant(
            **variant_fields,
            inverse_relation=relation,
            noise_operation=NoiseOperation.DELETION,
        )


def test_paraphrase_has_no_operation_or_relation(variant_fields):
    variant = QuestionVariant(**variant_fields)
    assert variant.noise_operation is None
    assert variant.inverse_relation is None
    with pytest.raises(ValueError, match="noise_operation"):
        QuestionVariant(**variant_fields, noise_operation=NoiseOperation.DELETION)
    with pytest.raises(ValueError, match="inverse_relation"):
        QuestionVariant(**variant_fields, inverse_relation=InverseRelation.NORTH_SOUTH)
