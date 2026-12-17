"""Explicit, versioned answer grammar; no semantic guessing or model calls."""

import json
import re

from .original_accuracy import normalize_answer


def parse_answer(raw, kind):
    """Lists: JSON array or comma/semicolon/newline/and separated entities.

    Rankings: JSON array (nested arrays are ties), or > separated ranks
    with = separated ties. Commas/newlines also separate ranks.
    Unsupported structured answers return None for subsequent human review.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    if kind not in {"Listing", "Ranking"}:
        return normalize_answer(raw, kind) or None
    text = raw.strip()
    if text.startswith("["):
        try:
            parts = json.loads(text)
        except ValueError:
            return None
        if not isinstance(parts, list):
            return None
    else:
        pattern = r"\s*>\s*|[,;\n]" if kind == "Ranking" else r"[,;\n]|\s+and\s+"
        parts = re.split(pattern, text, flags=re.IGNORECASE)
    groups = []
    for part in parts:
        if kind == "Ranking":
            items = (
                part
                if isinstance(part, list)
                else re.split(r"\s*=\s*", part)
                if isinstance(part, str)
                else []
            )
        else:
            items = [part]
        if not items or any(not isinstance(item, str) for item in items):
            return None
        normalized = [normalize_answer(item, "Single Entity") for item in items]
        if not all(normalized):
            return None
        groups.append(tuple(sorted(set(normalized))))
    if not groups:
        return None
    if kind == "Listing":
        return tuple(sorted({item for group in groups for item in group}))
    flattened = [item for group in groups for item in group]
    if len(flattened) != len(set(flattened)):
        return None
    return tuple(groups)


def score_answer(raw, reference, kind, *, success=True):
    expected = parse_answer(reference, kind)
    if expected is None:
        raise ValueError(f"unparseable {kind} reference: {reference!r}")
    parsed = parse_answer(raw, kind)
    usable = parsed is not None and success
    scores = {"exact_match": int(usable and parsed == expected)}
    if kind == "Listing":
        overlap = len(set(parsed or ()) & set(expected)) if usable else 0
        scores.update(
            list_precision=overlap / len(parsed) if usable else 0.0,
            list_recall=overlap / len(expected),
        )
    elif kind == "Ranking":
        # MapVerse RWP: average of Precision@K over K = 1..|reference|.
        # Ties are treated as sets at each position. Extra predictions
        # beyond |reference| reduce Precision@K at every position where
        # the predicted set is larger than the reference set.
        if not usable or parsed is None:
            scores["rank_wise_precision"] = 0.0
        else:
            precision_at_k = []
            for k, ref_tied in enumerate(expected, start=1):
                pred_tied = parsed[k - 1] if k - 1 < len(parsed) else ()
                if not ref_tied:
                    continue
                precision_at_k.append(
                    len(set(pred_tied) & set(ref_tied)) / len(ref_tied)
                )
            scores["rank_wise_precision"] = (
                sum(precision_at_k) / len(precision_at_k) if precision_at_k else 0.0
            )
    return parsed, scores


DIRECTION_WORDS = frozenset(
    {
        "north",
        "south",
        "east",
        "west",
        "above",
        "below",
        "left",
        "right",
    }
)

RELATIONS = {
    "north_south": {"north": "south", "south": "north"},
    "east_west": {"east": "west", "west": "east"},
    "above_below": {"above": "below", "below": "above"},
    "left_right": {"left": "right", "right": "left"},
}

# Only these answer types can be checked with the entity-inverse rule.
# Listing, Ranking, Counting, Boolean and Reasoning are unsupported and
# are counted separately rather than silently treated as entities.
SUPPORTED_ENTITY_ANSWER_TYPES = frozenset({"Single Entity"})


def classify_inverse_pair(reference, answer_type, relation):
    """Classify an inverse pair as 'direction', 'entity', or 'unsupported'.

    Direction: the *original* question's normalized reference is a compass
    or relative direction and the relation is a supported flip. The check
    uses the model's own answers (swap consistency).

    Entity: the answer type is Single Entity; the check compares the model's
    inverse answer to the inverse question's reference. This measures
    inverse-question accuracy, not swap consistency, and must be reported
    separately from the direction rate.

    Unsupported: anything else (Listing, Ranking, Counting, Boolean,
    Reasoning) or an unparseable reference. Not scored.
    """
    if reference is None:
        return "unsupported"
    if relation not in RELATIONS:
        return "unsupported"
    if isinstance(reference, str) and reference.strip().casefold() in DIRECTION_WORDS:
        return "direction"
    if answer_type in SUPPORTED_ENTITY_ANSWER_TYPES:
        return "entity"
    return "unsupported"


def equivariant(original, inverse, relation, *, answer_class, inverse_reference=None):
    """Check an inverse pair using an explicit, caller-supplied class.

    ``original``, ``inverse`` and ``inverse_reference`` must already be
    normalized (parsed by ``parse_answer``). The caller classifies the pair
    with :func:`classify_inverse_pair` so that direction and entity cases
    are never conflated.

    Direction: returns True when the model's normalized inverse answer equals
    the flip of its normalized original answer under ``relation``. Neither
    answer is required to be correct; this measures swap consistency.

    Entity: returns True when the model's normalized inverse answer equals
    the inverse question's normalized reference. This measures inverse-
    question accuracy.

    Unsupported: returns False. Callers must not include such pairs in an
    equivariance rate.
    """
    if answer_class == "direction":
        if not isinstance(original, str) or not isinstance(inverse, str):
            return False
        orig = original.strip().casefold()
        inv = inverse.strip().casefold()
        if not orig or not inv:
            return False
        relation_map = RELATIONS.get(relation)
        if relation_map is None:
            return False
        return relation_map.get(orig) == inv

    if answer_class == "entity":
        if inverse is None or inverse_reference is None:
            return False
        return inverse == inverse_reference

    return False
