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
        # Each reference rank contributes equally; ties require set equality.
        scores["rank_wise_precision"] = sum(
            int(usable and index < len(parsed) and parsed[index] == rank)
            for index, rank in enumerate(expected)
        ) / max(len(expected), len(parsed or ()))
    return parsed, scores


RELATIONS = {
    "north_south": {"north": "south", "south": "north"},
    "east_west": {"east": "west", "west": "east"},
    "above_below": {"above": "below", "below": "above"},
    "left_right": {"left": "right", "right": "left"},
}


def equivariant(original, inverse, relation):
    return (
        isinstance(original, str)
        and original in RELATIONS[relation]
        and RELATIONS[relation][original] == inverse
    )
