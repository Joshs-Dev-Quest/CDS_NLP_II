"""Model-independent inference contracts; no ML libraries are imported."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from nlp_project.data.schema import PerturbationType
from nlp_project.models.config import ModelConfig


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")


@dataclass(frozen=True, kw_only=True)
class InferenceInput:
    """One question and its unchanged source image, without reference answers.

    Originals and variants use separate ID namespaces. Metadata is for result
    association only; adapters pass only the question/prompt and image to the
    model. Image existence and containment are checked by the data loader.
    """

    original_question_id: str
    map_id: str
    question: str
    image_path: Path
    variant_id: str | None = None
    perturbation_type: PerturbationType | None = None

    def __post_init__(self) -> None:
        for name in ("original_question_id", "map_id", "question"):
            _require_text(name, getattr(self, name))
        if not isinstance(self.image_path, Path) or not self.image_path.is_absolute():
            raise ValueError("image_path must be an absolute Path from LoadedDataset")
        if self.variant_id is None:
            if self.perturbation_type is not None:
                raise ValueError("an original cannot have a perturbation_type")
        else:
            _require_text("variant_id", self.variant_id)
            if not isinstance(self.perturbation_type, PerturbationType):
                raise ValueError("a variant requires a PerturbationType")

    @property
    def input_id(self) -> str:
        """Stable identifier even when an original and a variant share an ID."""
        if self.variant_id is None:
            return f"original:{self.original_question_id}"
        return f"variant:{self.variant_id}"


@dataclass(frozen=True, kw_only=True)
class ModelOutput:
    """Unnormalized generated text from one adapter call.

    Empty/whitespace answers are valid outputs, to be recorded as missing by
    the future runner. None means token/limit information is unavailable.
    Exceptions propagate to the runner, which will record failed attempts.
    """

    raw_answer: str
    generated_tokens: int | None = None
    hit_token_limit: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.raw_answer, str):
            raise TypeError("raw_answer must be a string, including for empty answers")
        if self.generated_tokens is not None and (
            type(self.generated_tokens) is not int or self.generated_tokens < 0
        ):
            raise ValueError("generated_tokens must be a non-negative integer or None")
        if self.hit_token_limit is not None and type(self.hit_token_limit) is not bool:
            raise ValueError("hit_token_limit must be a boolean or None")


class ModelAdapter(Protocol):
    """Contract for Qwen, InternVL, and lightweight test doubles.

    Construction must not load weights. load() explicitly prepares the pinned
    model with generation/runtime settings supplied at construction. generate()
    uses build_prompt(request.question), the model's native chat template and
    a fresh conversation, returning only generated text from one greedy call.
    The caller owns load/close; close() must tolerate partial loading failures.
    """

    @property
    def config(self) -> ModelConfig:
        """Identity and revision of the adapter's model."""
        ...

    def load(self) -> None:
        """Explicitly load weights and processors for inference only."""
        ...

    def generate(self, request: InferenceInput) -> ModelOutput:
        """Answer a single independent input; do not normalize or retry."""
        ...

    def close(self) -> None:
        """Release any model resources owned by this adapter."""
        ...
