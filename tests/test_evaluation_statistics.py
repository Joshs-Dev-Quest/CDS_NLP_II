"""Statistical checks with analytic/exhaustive answers, no models or services."""

from copy import deepcopy
from itertools import product
import json
import random

import pytest

from test_evaluation_metrics import dataset_files as dataset_files
from test_evaluation_metrics import experiment as experiment

from nlp_project.evaluation.statistics import evaluate_hypotheses


def study(maps, *, models=("qwen",)):
    """Each map contains pairs of binary paraphrase/noise invariance outcomes."""
    question_maps, groups = {}, []
    for map_id, outcomes in maps.items():
        for index, (paraphrase, noise) in enumerate(outcomes):
            question = f"{map_id}-{index}"
            question_maps[question] = map_id
            for model in models:
                for condition, stable in (("paraphrase", paraphrase), ("noise", noise)):
                    groups.append(
                        dict(
                            model_id=model,
                            original_question_id=question,
                            condition=condition,
                            stable=bool(stable),
                            complete=True,
                        )
                    )
    return dict(
        groups=groups,
        question_maps=question_maps,
        model_ids=list(models),
        execution_mode="main",
        comparison_version="structured-comparison-v2",
    )


def exact_permutation_p(cluster_sums):
    """Enumerate the tiny null distribution independently of Monte Carlo code."""
    observed = abs(sum(cluster_sums))
    distribution = [
        abs(sum(sign * value for sign, value in zip(signs, cluster_sums)))
        for signs in product((-1, 1), repeat=len(cluster_sums))
    ]
    return sum(value >= observed for value in distribution) / len(distribution)


def test_question_weighting_and_map_bootstrap_with_unequal_map_sizes():
    data = study({"a": [(1, 0)] * 9, "b": [(0, 1)]})
    result = evaluate_hypotheses(**data)["models"][0]
    assert result["status"] == "complete"
    assert result["question_count"] == result["paired_question_count"] == 10
    assert result["map_count"] == 2
    assert result["paraphrase_invariance_rate"] == 0.9
    assert result["noise_invariance_rate"] == 0.1
    assert result["difference"] == 0.8  # Mean of map means would incorrectly be zero.
    # The full bootstrap support is [-1, .8, 1], with probabilities [.25,.5,.25].
    assert result["ci95_lower"] == -1
    assert result["ci95_upper"] == 1
    assert result["p_value"] == 1
    assert result["significant"] is False


def test_resamples_whole_maps_not_individual_questions():
    data = study({"a": [(1, 0)] * 50, "b": [(1, 0)] * 50, "c": [(1, 0)] * 50})
    result = evaluate_hypotheses(**data)["models"][0]
    # Only 3 independent swaps, NOT 150. Two of eight configurations are extreme.
    assert exact_permutation_p([50, 50, 50]) == 0.25
    assert result["p_value"] == pytest.approx(0.25, abs=0.015)
    assert result["ci95_lower"] == result["ci95_upper"] == 1
    assert result["significant"] is False  # A degenerate CI is not a significance test.
    mixed = study({"a": [(1, 0)] * 100, "b": [(0, 1)] * 100})
    interval = evaluate_hypotheses(**mixed)["models"][0]
    # Question-level resampling would incorrectly give a narrow interval near 0.
    assert (interval["ci95_lower"], interval["ci95_upper"]) == (-1, 1)


def test_within_map_opposing_questions_are_swapped_together():
    data = study({"a": [(1, 0), (0, 1)], "b": [(1, 0), (0, 1)]})
    result = evaluate_hypotheses(**data)["models"][0]
    assert result["difference"] == 0
    assert result["ci95_lower"] == result["ci95_upper"] == 0
    assert result["p_value"] == 1


def test_two_sided_test_and_interval_reverse_with_condition_labels():
    data = study({str(i): [(1, 0)] for i in range(7)})
    positive = evaluate_hypotheses(**data)["models"][0]
    for row in data["groups"]:
        row["condition"] = "noise" if row["condition"] == "paraphrase" else "paraphrase"
    negative = evaluate_hypotheses(**data)["models"][0]
    assert positive["difference"] == -negative["difference"] == 1
    assert positive["ci95_lower"] == -negative["ci95_upper"]
    assert positive["ci95_upper"] == -negative["ci95_lower"]
    assert positive["p_value"] == negative["p_value"]
    assert positive["p_value"] == pytest.approx(exact_permutation_p([1] * 7), abs=0.006)
    assert positive["significant"] is negative["significant"] is True


def test_bonferroni_keeps_two_test_family_even_for_one_model():
    result = evaluate_hypotheses(**study({str(i): [(1, 0)] for i in range(6)}))
    model = result["models"][0]
    assert result["alpha"] == 0.025
    assert result["family_size"] == 2
    assert 0.025 < model["p_value"] < 0.05
    assert model["p_value_bonferroni"] == 2 * model["p_value"]
    assert model["significant"] is False


def test_monte_carlo_counts_include_ties_and_plus_one():
    result = evaluate_hypotheses(**study({str(i): [(1, 0)] for i in range(25)}))
    model = result["models"][0]
    assert result["bootstrap_resamples"] == result["permutation_resamples"] == 10_000
    assert model["p_value"] == (model["permutation_extreme_count"] + 1) / 10_001
    assert model["permutation_extreme_count"] == 0
    assert model["p_value"] > 0
    tied = evaluate_hypotheses(**study({"a": [(0, 0)], "b": [(1, 1)]}))["models"][0]
    assert tied["permutation_extreme_count"] == 10_000
    assert tied["p_value_bonferroni"] == 1


def test_pairing_is_by_question_and_model_ids_not_row_order():
    data = study({"a": [(1, 0), (0, 1)], "b": [(1, 0)]}, models=("qwen", "internvl"))
    for row in data["groups"]:
        if row["model_id"] == "internvl":
            row["stable"] = False
    original_data = deepcopy(data)
    state = random.getstate()
    first = evaluate_hypotheses(**data)
    assert data == original_data
    assert random.getstate() == state  # No pollution of a caller's global RNG.
    random.Random(19).shuffle(data["groups"])
    data["model_ids"].reverse()
    data["question_maps"] = dict(reversed(list(data["question_maps"].items())))
    assert evaluate_hypotheses(**data) == first
    results = {m["model_id"]: m for m in first["models"]}
    assert results["qwen"]["difference"] == 1 / 3
    assert results["internvl"]["difference"] == 0
    assert first["bootstrap_seed"] == 42 and first["permutation_seed"] == 43
    assert json.loads(json.dumps(first, allow_nan=False)) == first
    assert all("map_id" in pair for pair in first["pairs"])


def test_model_subsets_use_same_random_streams_and_results():
    data = study({"a": [(1, 0)], "b": [(0, 1)]}, models=("internvl", "qwen"))
    together = evaluate_hypotheses(**data)
    data["model_ids"] = ["qwen"]
    data["groups"] = [row for row in data["groups"] if row["model_id"] == "qwen"]
    assert evaluate_hypotheses(**data)["models"][0] == together["models"][1]


def test_seed_inputs_and_comparison_version_are_part_of_report_identity():
    data = study({"a": [(1, 0)], "b": [(1, 0)], "c": [(1, 0)]})
    first = evaluate_hypotheses(**data)
    assert evaluate_hypotheses(**data) == first
    changed = evaluate_hypotheses(**data, seed=7)
    assert changed["statistics_sha256"] != first["statistics_sha256"]
    assert changed["permutation_seed"] == 8
    assert (
        changed["models"][0]["permutation_extreme_count"]
        != first["models"][0]["permutation_extreme_count"]
    )
    data["comparison_version"] = "future-version"
    assert (
        evaluate_hypotheses(**data)["statistics_sha256"] != first["statistics_sha256"]
    )
    data["comparison_version"] = first["comparison_version"]
    data["groups"][0]["stable"] = False
    assert (
        evaluate_hypotheses(**data)["statistics_sha256"] != first["statistics_sha256"]
    )


@pytest.mark.parametrize(
    "case,reason",
    [
        ("empty", "no_questions"),
        ("one_map", "fewer_than_two_maps"),
        ("smoke", "smoke_run"),
        ("missing_condition", "unpaired_questions"),
        ("missing_question", "unpaired_questions"),
        ("incomplete", "incomplete_variant_groups"),
    ],
)
def test_unsuitable_data_has_explicit_reasons_and_no_inferential_numbers(case, reason):
    data = study({"a": [(1, 0)], "b": [(0, 0)]})
    if case == "empty":
        data = study({})
    elif case == "one_map":
        data["question_maps"] = {q: "same-map" for q in data["question_maps"]}
    elif case == "smoke":
        data["execution_mode"] = "smoke"
    elif case == "missing_condition":
        data["groups"].pop()
    elif case == "missing_question":
        data["question_maps"]["missing"] = "c"
    elif case == "incomplete":
        data["groups"][-1]["complete"] = False
    report = evaluate_hypotheses(**data)
    result = report["models"][0]
    assert result["status"] == "not_applicable"
    assert reason in result["reasons"]
    for key in (
        "p_value",
        "p_value_bonferroni",
        "ci95_lower",
        "ci95_upper",
        "significant",
    ):
        assert result[key] is None
    if case in {"missing_condition", "missing_question", "smoke", "empty"}:
        assert result["difference"] is None
    if case.startswith("missing"):
        assert result["unpaired_question_count"] == 1
    json.dumps(report, allow_nan=False)


def test_missing_predictions_scored_as_failures_are_not_dropped():
    # complete describes the variant design, not whether inference succeeded.
    data = study({"a": [(0, 0)], "b": [(0, 0)]})
    result = evaluate_hypotheses(**data)["models"][0]
    assert result["status"] == "complete"
    assert result["paired_question_count"] == 2
    assert result["difference"] == 0 and result["p_value"] == 1


def test_pilot_is_exploratory_and_inverse_groups_do_not_change_the_main_test():
    data = study({"a": [(1, 0)], "b": [(0, 1)]})
    data["execution_mode"] = "pilot"
    expected = evaluate_hypotheses(**data)
    assert expected["analysis_role"] == "exploratory"
    data["groups"].append(
        dict(model_id="qwen", original_question_id="a-0", condition="inverse_relation")
    )
    assert evaluate_hypotheses(**data) == expected


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda d: d.update(seed=True), "seed"),
        (lambda d: d.update(seed=-1), "seed"),
        (lambda d: d.update(seed=1.5), "seed"),
        (lambda d: d.update(execution_mode="invalid"), "execution_mode"),
        (lambda d: d.update(comparison_version=""), "comparison_version"),
        (lambda d: d.update(model_ids="qwen"), "model_ids"),
        (lambda d: d.update(model_ids=[]), "model_ids"),
        (lambda d: d.update(model_ids=["qwen", "qwen"]), "duplicates"),
        (lambda d: d.update(model_ids=["a", "b", "c"]), "one or two"),
        (lambda d: d["question_maps"].update({"a-0": ""}), "map_id"),
        (lambda d: d["groups"].append(d["groups"][0]), "duplicate"),
        (lambda d: d["groups"][0].update(model_id="unknown"), "unknown model"),
        (
            lambda d: d["groups"][0].update(original_question_id="unknown"),
            "unknown original",
        ),
        (lambda d: d["groups"][0].update(condition="typo"), "condition"),
        (lambda d: d["groups"][0].update(stable=1), "booleans"),
        (lambda d: d["groups"][0].update(complete="true"), "booleans"),
        (lambda d: d["groups"][0].update(complete=False), "cannot be stable"),
    ],
)
def test_malformed_inputs_are_errors_not_non_significant_results(change, message):
    data = study({"a": [(1, 0)], "b": [(0, 1)]})
    change(data)
    with pytest.raises(ValueError, match=message):
        evaluate_hypotheses(**data)


def test_existing_metric_groups_can_be_used_without_reinterpreting_answers(experiment):
    from pathlib import Path

    from nlp_project.data.loader import load_csv_records
    from nlp_project.evaluation.metrics import evaluate_metrics

    evaluation = evaluate_metrics(**experiment)
    output = Path(evaluation["output_dir"])
    metric_report = json.loads((output / "metrics.json").read_text())
    groups = [
        json.loads(line) for line in (output / "groups.jsonl").read_text().splitlines()
    ]
    questions = load_csv_records(experiment["questions_csv"])
    result = evaluate_hypotheses(
        groups=groups,
        question_maps={q["question_id"]: q["map_id"] for q in questions},
        model_ids=[m["model_id"] for m in evaluation["models"]],
        execution_mode="pilot",
        comparison_version=metric_report["comparison"],
    )
    by_model = {m["model_id"]: m for m in evaluation["models"]}
    for model in result["models"]:
        original = by_model[model["model_id"]]
        assert model["status"] == "complete"
        assert model["difference"] == (
            original["paraphrase_invariance_rate"] - original["noise_invariance_rate"]
        )
        assert model["question_count"] == model["paired_question_count"] == 2
    assert result["analysis_role"] == "exploratory"
