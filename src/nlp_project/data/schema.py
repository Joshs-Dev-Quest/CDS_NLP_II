"""Internal schema for prepared original questions, before perturbation.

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
