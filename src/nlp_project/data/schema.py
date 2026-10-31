"""Internal schemas for prepared original questions and their variants.

Constructors validate required fields and Python types without coercion.
Conversion from MapVerse records belongs to the data preparation and import steps.
"""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


def _require_type(name: str, value: object, expected: type) -> None:
    if not isinstance(value, expected):
        raise TypeError(
            f"{name} must be {expected.__name__}, got {type(value).__name__}"
        )


def _require_text(name: str, value: str) -> None:
    _require_type(name, value, str)
    if not value.strip():
        raise ValueError(f"{name} must not be empty or whitespace-only")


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

    def __post_init__(self) -> None:
        _require_text("question_id", self.question_id)
        _require_text("map_id", self.map_id)
        _require_text("question", self.question)
        _require_text("reference_answer", self.reference_answer)
        _require_type("image_path", self.image_path, Path)
        _require_type("map_type", self.map_type, MapType)
        _require_type("answer_type", self.answer_type, AnswerType)
        _require_type("requires_legend", self.requires_legend, bool)
        _require_type("reasoning_classes", self.reasoning_classes, frozenset)
        if not self.reasoning_classes:
            raise ValueError("reasoning_classes must contain at least one class")
        for reasoning_class in self.reasoning_classes:
            _require_type("reasoning_classes item", reasoning_class, ReasoningClass)


@dataclass(frozen=True, kw_only=True)
class QuestionVariant:
    """One prepared perturbation linked to an original question (PER-01–08).

    The original supplies the unchanged image, map metadata and answer type.
    ``reference_answer`` stays unchanged for paraphrases and character noise;
    for inversions it contains the expected answer after swapping the objects.

    Character noise requires ``noise_operation``; inversions require
    ``inverse_relation``. Other conditions leave these fields as ``None``.
    Field types and these conditional requirements are checked on construction.
    """

    variant_id: str
    original_question_id: str
    question: str
    reference_answer: str
    perturbation_type: PerturbationType
    noise_operation: NoiseOperation | None = None
    inverse_relation: InverseRelation | None = None

    def __post_init__(self) -> None:
        _require_text("variant_id", self.variant_id)
        _require_text("original_question_id", self.original_question_id)
        _require_text("question", self.question)
        _require_text("reference_answer", self.reference_answer)
        _require_type("perturbation_type", self.perturbation_type, PerturbationType)
        if self.perturbation_type == PerturbationType.CHARACTER_NOISE:
            _require_type("noise_operation", self.noise_operation, NoiseOperation)
        elif self.noise_operation is not None:
            raise ValueError("noise_operation is only allowed for character_noise")
        if self.perturbation_type == PerturbationType.INVERSE_RELATION:
            _require_type("inverse_relation", self.inverse_relation, InverseRelation)
        elif self.inverse_relation is not None:
            raise ValueError("inverse_relation is only allowed for inverse_relation")
