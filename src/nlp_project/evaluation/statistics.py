"""Paired question-level contrasts with map-cluster resampling (STA-01–05).

Pure calculation: no files, MLflow, workflow configuration or model imports.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import hashlib
import json
import random

VERSION = "paired-map-invariance-v1"
RESAMPLES = 10_000
DEFAULT_SEED = 42
FAMILY_SIZE = 2
ALPHA = 0.05 / FAMILY_SIZE
CONDITIONS = ("paraphrase", "noise")


def _identifier(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")


def _percentile(ordered, probability):
    """Linear interpolation at (n - 1) * p; ordered must be non-empty."""
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def _resample(clusters, seed):
    """Each cluster is (sum of paired differences, number of questions)."""
    bootstrap_rng = random.Random(seed)
    permutation_rng = random.Random(seed + 1)
    observed_sum = sum(difference for difference, _ in clusters)
    bootstrap = []
    extreme = 0
    for _ in range(RESAMPLES):
        # Resample maps uniformly, retaining ALL questions in each selected map.
        # Recompute the question-weighted rate, including duplicated map sizes.
        sample = [clusters[bootstrap_rng.randrange(len(clusters))] for _ in clusters]
        bootstrap.append(sum(d for d, _ in sample) / sum(n for _, n in sample))
        # One sign per map swaps BOTH conditions for ALL its questions together.
        permuted_sum = sum(
            d if permutation_rng.getrandbits(1) else -d for d, _ in clusters
        )
        # The denominator is constant across permutations. Integer sums avoid
        # floating-point tie errors when counting both tails, including equality.
        extreme += abs(permuted_sum) >= abs(observed_sum)
    bootstrap.sort()
    return {
        "ci95_lower": _percentile(bootstrap, 0.025),
        "ci95_upper": _percentile(bootstrap, 0.975),
        "p_value": (extreme + 1) / (RESAMPLES + 1),
        "permutation_extreme_count": extreme,
    }


def evaluate_hypotheses(
    *,
    groups: Iterable[Mapping],
    question_maps: Mapping[str, str],
    model_ids: Sequence[str],
    execution_mode: str,
    comparison_version: str,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Test paraphrase-minus-noise invariance separately for each model.

    ``groups`` accepts the records produced for ``groups.jsonl`` by the metric
    evaluator. ``question_maps`` maps every expected original question to its
    map, from the same frozen CSV used to score those groups. Pair by IDs, never
    row position. Inversion groups are ignored; subgroups are not tested here.

    Invalid records raise ValueError. Unsuitable study data return per-model
    ``not_applicable`` results with reasons and null inferential quantities.
    No questions are silently dropped. Failed/missing predictions already scored
    as stable=False remain failures; incomplete *variant designs* block testing.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if execution_mode not in ("smoke", "pilot", "main"):
        raise ValueError("execution_mode must be smoke, pilot or main")
    _identifier(comparison_version, "comparison_version")
    if not isinstance(question_maps, Mapping):
        raise ValueError("question_maps must map original question IDs to map IDs")
    for question, map_id in question_maps.items():
        _identifier(question, "original_question_id")
        _identifier(map_id, f"map_id for {question}")
    if isinstance(model_ids, (str, bytes)) or not isinstance(model_ids, Sequence):
        raise ValueError("model_ids must be a sequence of one or two model IDs")
    if not 1 <= len(model_ids) <= FAMILY_SIZE:
        raise ValueError("model_ids must contain one or two model IDs")
    for model_id in model_ids:
        _identifier(model_id, "model_id")
    if len(set(model_ids)) != len(model_ids):
        raise ValueError("model_ids must not contain duplicates")
    models = sorted(model_ids)
    indexed = {}
    for row in groups:
        if not isinstance(row, Mapping):
            raise ValueError("each group must be a mapping")
        model, question = row.get("model_id"), row.get("original_question_id")
        _identifier(model, "group model_id")
        _identifier(question, "group original_question_id")
        if model not in models:
            raise ValueError(f"group refers to unknown model_id: {model}")
        if question not in question_maps:
            raise ValueError(
                f"group refers to unknown original_question_id: {question}"
            )
        condition = row.get("condition")
        if condition == "inverse_relation":
            continue
        if condition not in CONDITIONS:
            raise ValueError(f"unknown invariance condition: {condition!r}")
        if type(row.get("stable")) is not bool or type(row.get("complete")) is not bool:
            raise ValueError(
                f"stable and complete must be booleans: {model}/{question}"
            )
        if row["stable"] and not row["complete"]:
            raise ValueError(
                f"an incomplete group cannot be stable: {model}/{question}"
            )
        key = (model, question, condition)
        if key in indexed:
            raise ValueError(
                f"duplicate invariance group: {model}/{question}/{condition}"
            )
        indexed[key] = {"stable": row["stable"], "complete": row["complete"]}

    pairs, summaries = [], []
    for model in models:
        model_pairs = []
        for question, map_id in sorted(question_maps.items()):
            pair = {
                "model_id": model,
                "original_question_id": question,
                "map_id": map_id,
                **{c: indexed.get((model, question, c)) for c in CONDITIONS},
            }
            model_pairs.append(pair)
        pairs.extend(model_pairs)
        paired = [p for p in model_pairs if all(p[c] is not None for c in CONDITIONS)]
        incomplete = sum(
            any(p[c] is not None and not p[c]["complete"] for c in CONDITIONS)
            for p in model_pairs
        )
        reasons = []
        if execution_mode == "smoke":
            reasons.append("smoke_run")
        if not model_pairs:
            reasons.append("no_questions")
        if len(paired) != len(model_pairs):
            reasons.append("unpaired_questions")
        if incomplete:
            reasons.append("incomplete_variant_groups")
        map_count = len({p["map_id"] for p in paired})
        if map_count < 2:
            reasons.append("fewer_than_two_maps")
        summary = {
            "model_id": model,
            "status": "not_applicable" if reasons else "complete",
            "reasons": reasons,
            "question_count": len(model_pairs),
            "paired_question_count": len(paired),
            "unpaired_question_count": len(model_pairs) - len(paired),
            "incomplete_question_count": incomplete,
            "map_count": map_count,
            "paraphrase_invariance_rate": None,
            "noise_invariance_rate": None,
            "difference": None,
            "ci95_lower": None,
            "ci95_upper": None,
            "p_value": None,
            "p_value_bonferroni": None,
            "significant": None,
            "permutation_extreme_count": None,
        }
        # Never silently substitute a complete-case contrast for the full study.
        if paired and len(paired) == len(model_pairs) and execution_mode != "smoke":
            totals = {c: sum(p[c]["stable"] for p in paired) for c in CONDITIONS}
            summary.update(
                paraphrase_invariance_rate=totals["paraphrase"] / len(paired),
                noise_invariance_rate=totals["noise"] / len(paired),
                difference=(totals["paraphrase"] - totals["noise"]) / len(paired),
            )
        if not reasons:
            by_map = defaultdict(list)
            for pair in paired:
                by_map[pair["map_id"]].append(
                    int(pair["paraphrase"]["stable"]) - int(pair["noise"]["stable"])
                )
            clusters = [
                (sum(values), len(values)) for _, values in sorted(by_map.items())
            ]
            summary.update(_resample(clusters, seed))
            summary["p_value_bonferroni"] = min(1.0, FAMILY_SIZE * summary["p_value"])
            summary["significant"] = summary["p_value"] < ALPHA
        summaries.append(summary)

    identity = {
        "schema_version": 1,
        "method_version": VERSION,
        "comparison_version": comparison_version,
        "execution_mode": execution_mode,
        "analysis_role": "confirmatory" if execution_mode == "main" else "exploratory",
        "contrast": "paraphrase_minus_noise",
        "null_hypothesis": "difference = 0",
        "alternative": "two-sided",
        "estimand": "question_weighted_invariance_rate_difference",
        "cluster": "map_id",
        "confidence_level": 0.95,
        "bootstrap_method": "paired_map_percentile_linear",
        "bootstrap_resamples": RESAMPLES,
        "bootstrap_seed": seed,
        "permutation_method": "paired_map_sign_flip_absolute_plus_one",
        "permutation_resamples": RESAMPLES,
        "permutation_seed": seed + 1,
        "rng": "python.random.Random/MT19937",
        "family_size": FAMILY_SIZE,
        "alpha": ALPHA,
        "model_ids": models,
        "pairs": pairs,
    }
    digest = hashlib.sha256(
        json.dumps(
            identity, sort_keys=True, ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()
    return {**identity, "statistics_sha256": digest, "models": summaries}
