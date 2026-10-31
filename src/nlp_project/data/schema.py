"""Internal schemas for prepared original questions and their variants.

These types describe the data contract; runtime validation and conversion from
MapVerse records belong to the loader and data preparation steps.
"""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class MapType(StrEnum):
    """Map categories included in the research sample (DAT-01)."""

    CHOROPLETH = "Choropleth"
    NETWORK = "Network"
    MARKER = "Marker"


class ReasoningClass(StrEnum):
    """Research labels; a question can belong to multiple classes (DAT-02)."""

    VISUAL = "Visual"
    SPATIAL = "Spatial"
    COMPARATIVE = "Comparative"


class AnswerType(StrEnum):
    """MapVerse answer categories, retained for format-specific evaluation."""

    BOOLEAN = "Boolean"
    SINGLE_ENTITY = "Single Entity"
    COUNTING = "Counting"
    LISTING = "Listing"
    RANKING = "Ranking"
    REASONING = "Reasoning"


class PerturbationType(StrEnum):
    """Conditions evaluated separately for invariance and equivariance."""

    PARAPHRASE = "paraphrase"
    CHARACTER_NOISE = "character_noise"
    INVERSE_RELATION = "inverse_relation"


class NoiseOperation(StrEnum):
    """Character edits used to create the three noise variants (PER-03)."""

    DELETION = "deletion"
    DUPLICATION = "duplication"
    TRANSPOSITION = "transposition"


class InverseRelation(StrEnum):
    """Bidirectional answer transformations fixed before evaluation (PER-06)."""

    NORTH_SOUTH = "north_south"
    EAST_WEST = "east_west"
    ABOVE_BELOW = "above_below"
    LEFT_RIGHT = "left_right"


@dataclass(frozen=True, kw_only=True)
class OriginalQuestion:
    """One prepared original question with its reference answer and metadata.

    IDs are stable strings assigned during data preparation. ``map_id`` groups
    questions on the same map for clustered evaluation. ``image_path`` is
    relative to the configured image directory. The reference answer remains
    unparsed text, including any list ordering or ranking ties.

    ``reasoning_classes`` contains all applicable research labels.
    ``requires_legend`` is an explicit manual annotation, with no default.
    """

    question_id: str
    map_id: str
    image_path: Path
    map_type: MapType
    question: str
    reference_answer: str
    answer_type: AnswerType
    reasoning_classes: frozenset[ReasoningClass]
    requires_legend: bool


@dataclass(frozen=True, kw_only=True)
class QuestionVariant:
    """One prepared perturbation linked to an original question (PER-01–08).

    The original supplies the unchanged image, map metadata and answer type.
    ``reference_answer`` stays unchanged for paraphrases and character noise;
    for inversions it contains the expected answer after swapping the objects.

    Character noise requires ``noise_operation``; inversions require
    ``inverse_relation``. Other conditions leave these fields as ``None``.
    These conditional requirements are a contract for future validation, not
    checks performed by this dataclass.
    """

    variant_id: str
    original_question_id: str
    question: str
    reference_answer: str
    perturbation_type: PerturbationType
    noise_operation: NoiseOperation | None = None
    inverse_relation: InverseRelation | None = None
