"""Tests for inverse equivariance: classification, normalization, unsupported types."""

import pytest

from nlp_project.evaluation.formats import (
    DIRECTION_WORDS,
    classify_inverse_pair,
    equivariant,
)


def test_classify_direction_when_reference_is_direction():
    assert classify_inverse_pair("north", "Single Entity", "north_south") == "direction"


def test_classify_entity_when_reference_is_entity():
    assert (
        classify_inverse_pair("chino hills state park", "Single Entity", "north_south")
        == "entity"
    )


def test_classify_unsupported_when_relation_unknown():
    assert classify_inverse_pair("north", "Single Entity", "near_far") == "unsupported"


def test_classify_unsupported_for_listing():
    assert (
        classify_inverse_pair(("a", "b"), "Listing", "north_south") == "unsupported"
    )


def test_classify_unsupported_for_counting():
    assert classify_inverse_pair("4", "Counting", "north_south") == "unsupported"


def test_classify_unsupported_for_boolean():
    assert classify_inverse_pair("no", "Boolean", "north_south") == "unsupported"


def test_classify_unsupported_for_none_reference():
    assert classify_inverse_pair(None, "Single Entity", "north_south") == "unsupported"


def test_direction_swap_accepts_correct_flip():
    assert equivariant("north", "south", "north_south", answer_class="direction")


def test_direction_swap_rejects_wrong_flip():
    assert not equivariant("north", "east", "north_south", answer_class="direction")


def test_direction_swap_accepts_uppercase():
    assert equivariant("North", "south", "north_south", answer_class="direction")


def test_direction_swap_returns_false_when_original_is_entity():
    assert not equivariant(
        "chino hills state park", "irvine", "north_south", answer_class="direction"
    )


def test_direction_swap_returns_false_when_relation_unsupported():
    assert not equivariant("north", "south", "near_far", answer_class="direction")


def test_entity_match_accepts_equal_normalized_reference():
    # The caller must pass normalized strings, not raw text.
    assert equivariant(
        "chino hills state park",
        "irvine",
        "north_south",
        answer_class="entity",
        inverse_reference="irvine",
    )


def test_entity_match_rejects_when_reference_differs():
    assert not equivariant(
        "chino hills state park",
        "irvine",
        "north_south",
        answer_class="entity",
        inverse_reference="long beach",
    )


def test_entity_match_fails_when_reference_not_supplied():
    assert not equivariant(
        "chino hills state park",
        "irvine",
        "north_south",
        answer_class="entity",
    )


def test_entity_match_uses_normalized_reference_not_raw():
    """Regression: a raw punctuated reference must be normalized by the caller.

    Simulates what the caller does: normalize both sides via parse_answer.
    If a caller passed a raw reference with a trailing period, the comparison
    would fail; this test documents the contract.
    """
    from nlp_project.evaluation.formats import parse_answer

    raw_reference = "Irvine."
    normalized = parse_answer(raw_reference, "Single Entity")
    assert normalized == "irvine"
    assert equivariant(
        "chino hills state park",
        "irvine",
        "north_south",
        answer_class="entity",
        inverse_reference=normalized,
    )


def test_unsupported_class_returns_false():
    assert not equivariant("a", "b", "north_south", answer_class="unsupported")


def test_direction_words_are_lowercase():
    assert "north" in DIRECTION_WORDS
    assert "North" not in DIRECTION_WORDS