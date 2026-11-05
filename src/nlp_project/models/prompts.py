"""Shared text prompt; adapters supply their native image/chat formatting."""

PROMPT_VERSION = "map-vqa-v1"
PROMPT_INSTRUCTION = (
    "Answer the question using the provided map. "
    "Include all requested items in lists and rankings, "
    "and indicate any ranking ties."
)


def build_prompt(question: str) -> str:
    """Wrap verbatim question text, preserving deliberate character noise.

    No reference answers, perturbation labels, previous answers, or previous
    conversation turns belong in this prompt. Record PROMPT_VERSION and the
    rendered prompt in future run metadata when implementing the runner.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be non-empty text")
    return f"{PROMPT_INSTRUCTION}\n\nQuestion: {question}"
