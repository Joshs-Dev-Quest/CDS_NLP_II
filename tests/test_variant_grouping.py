"""Check variant references using real MapVerse texts and test-only metadata."""

import ast
from dataclasses import replace
from pathlib import Path

import pytest

from nlp_project.data.loader import (
    group_variants_by_question,
    load_csv_records,
    parse_original_question,
)
from nlp_project.data.schema import PerturbationType, QuestionVariant


@pytest.fixture
def questions():
    fixture = Path(__file__).parent / "fixtures/mapverse-original-questions.csv"
    rows = load_csv_records(fixture)
    questions = []
    for source_record, row in zip((22, 58), rows, strict=True):
        questions.append(
            parse_original_question(
                {
                    "question_id": f"mapverse-row-{source_record}",
                    "map_id": Path(row["image_name"]).stem,
                    "image_path": row["image_name"],
                    "map_type": row["map_type"].removeprefix("_").capitalize(),
                    "question": row["question"],
                    "reference_answer": row["correct_answer"],
                    "answer_type": row["answer_type"],
                    "reasoning_classes": ";".join(
                        ast.literal_eval(row["question_type"])
                    ),
                    "requires_legend": "false",  # Not a research annotation.
                }
            )
        )
    return questions


@pytest.fixture
def variants(questions):
    # Reuse original texts to test links, without generating perturbations.
    return [
        QuestionVariant(
            variant_id=f"{question.question_id}:schema-check-{index}",
            original_question_id=question.question_id,
            question=question.question,
            reference_answer=question.reference_answer,
            perturbation_type=PerturbationType.PARAPHRASE,
        )
        for index, question in enumerate((questions[1], questions[0], questions[1]))
    ]


def test_groups_interleaved_variants_in_input_order(questions, variants):
    original_questions = questions.copy()
    original_variants = variants.copy()

    groups = group_variants_by_question(questions, variants)

    assert list(groups) == [question.question_id for question in questions]
    assert groups[questions[0].question_id] == [variants[1]]
    assert groups[questions[1].question_id] == [variants[0], variants[2]]
    assert groups[questions[0].question_id][0] is variants[1]
    assert questions == original_questions
    assert variants == original_variants


def test_keeps_questions_without_variants(questions, variants):
    groups = group_variants_by_question(questions, [variants[1]])
    assert groups[questions[0].question_id] == [variants[1]]
    assert groups[questions[1].question_id] == []


def test_empty_variants_produce_separate_empty_lists(questions):
    groups = group_variants_by_question(questions, [])
    assert groups == {question.question_id: [] for question in questions}
    assert groups[questions[0].question_id] is not groups[questions[1].question_id]


def test_accepts_empty_dataset():
    assert group_variants_by_question([], []) == {}


def test_rejects_unknown_original_with_both_ids_in_error(questions, variants):
    missing = replace(
        variants[0], original_question_id=questions[0].question_id + ":missing"
    )
    with pytest.raises(ValueError) as error:
        group_variants_by_question(questions, [variants[1], missing])
    assert missing.variant_id in str(error.value)
    assert missing.original_question_id in str(error.value)
    assert "unknown original_question_id" in str(error.value)


def test_rejects_variants_without_any_originals(variants):
    with pytest.raises(ValueError, match="unknown original_question_id"):
        group_variants_by_question([], variants)


def test_references_are_matched_exactly(questions, variants):
    changed = replace(
        variants[0], original_question_id=variants[0].original_question_id.upper()
    )
    with pytest.raises(ValueError, match="unknown original_question_id"):
        group_variants_by_question(questions, [changed])


def test_rejects_duplicate_question_ids_before_grouping(questions, variants):
    duplicate = replace(questions[1], question_id=questions[0].question_id)
    with pytest.raises(ValueError, match="Duplicate question_id"):
        group_variants_by_question([questions[0], duplicate], variants)


def test_rejects_duplicate_variant_ids_across_originals(questions, variants):
    duplicate = replace(variants[1], variant_id=variants[0].variant_id)
    with pytest.raises(ValueError, match="Duplicate variant_id"):
        group_variants_by_question(questions, [variants[0], duplicate])


def test_groups_by_question_even_when_maps_are_shared(questions, variants):
    same_map = replace(
        questions[1],
        map_id=questions[0].map_id,
        image_path=questions[0].image_path,
        map_type=questions[0].map_type,
    )
    groups = group_variants_by_question([questions[0], same_map], variants)
    assert groups[questions[0].question_id] == [variants[1]]
    assert groups[same_map.question_id] == [variants[0], variants[2]]
