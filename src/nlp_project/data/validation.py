"""Checks across prepared question and variant records."""

from nlp_project.data.schema import OriginalQuestion, QuestionVariant


def validate_unique_ids(
    questions: list[OriginalQuestion], variants: list[QuestionVariant]
) -> None:
    """Reject duplicate IDs within each list without changing the records.

    Categories are checked by the schema constructors. Map IDs and references
    to the same original may repeat. Question and variant IDs are separate
    namespaces and are compared exactly as supplied.
    """
    question_ids = set()
    for question in questions:
        if question.question_id in question_ids:
            raise ValueError(f"Duplicate question_id: {question.question_id!r}")
        question_ids.add(question.question_id)

    variant_ids = set()
    for variant in variants:
        if variant.variant_id in variant_ids:
            raise ValueError(f"Duplicate variant_id: {variant.variant_id!r}")
        variant_ids.add(variant.variant_id)
