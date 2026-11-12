"""Scientific metric cases, using saved synthetic outputs only."""

import csv
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from test_dataset_loading import dataset_files as dataset_files
from test_model_runner import FakeAdapter
from nlp_project.data.loader import load_dataset
from nlp_project.models.config import load_model_config
from nlp_project.models.contracts import ModelOutput
from nlp_project.models.inputs import build_inference_inputs
from nlp_project.models.runner import run_inference
from nlp_project.evaluation.formats import parse_answer, score_answer, equivariant
from nlp_project.evaluation.metrics import evaluate_metrics


@pytest.mark.parametrize(
    "answer,reference,kind,expected",
    [
        (
            "B, A, A",
            "A and B",
            "Listing",
            {"exact_match": 1, "list_precision": 1, "list_recall": 1},
        ),
        (
            "B, C",
            "A, B",
            "Listing",
            {"exact_match": 0, "list_precision": 0.5, "list_recall": 0.5},
        ),
        (
            "",
            "A, B",
            "Listing",
            {"exact_match": 0, "list_precision": 0, "list_recall": 0},
        ),
        (
            "B = A > C",
            '[["A", "B"], "C"]',
            "Ranking",
            {"exact_match": 1, "rank_wise_precision": 1},
        ),
        (
            "B > A > C",
            "A > B > C",
            "Ranking",
            {"exact_match": 0, "rank_wise_precision": 1 / 3},
        ),
        (
            "A > B > C",
            "A > B",
            "Ranking",
            {"exact_match": 0, "rank_wise_precision": 2 / 3},
        ),
        ("A > A", "A > B", "Ranking", {"exact_match": 0, "rank_wise_precision": 0}),
        ("4.00", "4", "Counting", {"exact_match": 1}),
    ],
)
def test_formats(answer, reference, kind, expected):
    assert score_answer(answer, reference, kind)[1] == expected


def test_relation_transform_is_independent_of_reference_correctness():
    assert equivariant("south", "north", "north_south")
    assert not equivariant("east", "west", "north_south")
    assert not equivariant(None, None, "north_south")
    assert parse_answer("[broken", "Listing") is None
    with pytest.raises(ValueError, match="reference"):
        score_answer("A", "[broken", "Listing")


@pytest.fixture
def experiment(tmp_path, dataset_files):
    def write(path, rows):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    with dataset_files["questions"].open() as stream:
        qs = list(csv.DictReader(stream))
    qs[0]["reference_answer"] = "north"
    write(dataset_files["questions"], qs)
    variants = []
    for q in qs:
        for condition in ("paraphrase", "character_noise"):
            for i, operation in enumerate(("deletion", "duplication", "transposition")):
                variants.append(
                    dict(
                        variant_id=f"{q['question_id']}-{condition}-{i}",
                        original_question_id=q["question_id"],
                        question=f"{condition} {i} {q['question']}",
                        reference_answer=q["reference_answer"],
                        perturbation_type=condition,
                        noise_operation=operation
                        if condition == "character_noise"
                        else "",
                        inverse_relation="",
                    )
                )
    variants.append(
        dict(
            variant_id="inverse",
            original_question_id=qs[0]["question_id"],
            question="inverse question",
            reference_answer="south",
            perturbation_type="inverse_relation",
            noise_operation="",
            inverse_relation="north_south",
        )
    )
    write(dataset_files["variants"], variants)
    data = load_dataset(
        dataset_files["questions"], dataset_files["variants"], dataset_files["images"]
    )
    inputs = build_inference_inputs(data)
    config = load_model_config(Path(__file__).parents[1] / "configs/models.toml")
    # Qwen is consistently wrong on question 1, correct but unstable on question 2.
    # InternVL is correct and stable on both, with one missing noise result.
    adapters = []
    for cfg in (config.qwen, config.internvl):
        answers = []
        for item in inputs:
            first = item.original_question_id == qs[0]["question_id"]
            answer = ("south" if cfg == config.qwen else "north") if first else "4"
            if item.variant_id == "inverse":
                answer = "north" if cfg == config.qwen else "south"
            if (
                cfg == config.qwen
                and not first
                and item.variant_id
                and "paraphrase-2" in item.variant_id
            ):
                answer = "5"
            if (
                cfg == config.internvl
                and first
                and item.variant_id
                and "character_noise-2" in item.variant_id
            ):
                answer = ""
            answers.append(ModelOutput(raw_answer=answer))
        adapters.append(FakeAdapter(cfg, answers))
    summary = run_inference(
        inputs=inputs,
        adapters=adapters,
        output_dir=tmp_path / "run",
        generation=config.generation,
        runtime=config.runtime,
        execution_mode="pilot",
    )
    return dict(
        run_dir=summary.output_dir,
        questions_csv=dataset_files["questions"],
        variants_csv=dataset_files["variants"],
    )


def test_all_metrics_separate_wrong_stability_equivariance_and_accuracy(experiment):
    result = evaluate_metrics(**experiment)
    qwen, intern = result["models"]
    assert qwen["paraphrase_invariance_rate"] == 0.5
    assert qwen["noise_invariance_rate"] == 1
    assert qwen["stable_original_accuracy"] == 0
    assert qwen["unstable_original_accuracy"] == 1
    assert qwen["stable_original_count"] == qwen["unstable_original_count"] == 1
    assert qwen["inverse_equivariance_rate"] == 1
    assert qwen["inverse_both_correct_rate"] == 0
    assert intern["paraphrase_invariance_rate"] == 1
    assert intern["noise_invariance_rate"] == 0.5
    assert intern["stable_original_accuracy"] == 1
    assert intern["unstable_original_accuracy"] is None
    assert intern["inverse_both_correct_rate"] == 1
    assert intern["list_precision"] is None
    assert intern["list_precision_count"] == 0
    report = Path(result["output_dir"]) / "metrics.json"
    before = report.read_bytes()
    assert evaluate_metrics(**experiment)["output_dir"] == result["output_dir"]
    assert report.read_bytes() == before


def test_missing_variant_rows_remain_in_denominator(experiment):
    path = experiment["run_dir"]
    rows = [
        json.loads(line) for line in (path / "results.jsonl").read_text().splitlines()
    ]
    removed = rows.pop(1)
    (path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    metadata = json.loads((path / "metadata.json").read_text())
    metadata["status"] = "interrupted"
    metadata["result_count"] -= 1
    next(m for m in metadata["models"] if m["model_id"] == removed["model_id"])[
        "result_count"
    ] -= 1
    (path / "metadata.json").write_text(json.dumps(metadata))
    qwen = evaluate_metrics(**experiment)["models"][0]
    assert qwen["paraphrase_group_count"] == 2
    assert qwen["paraphrase_invariance_rate"] == 0
    assert qwen["stable_original_accuracy"] is None
    assert qwen["unstable_original_accuracy"] == 0.5


def test_incomplete_triplets_are_reported(dataset_files, tmp_path):
    data = load_dataset(
        dataset_files["questions"], dataset_files["variants"], dataset_files["images"]
    )
    config = load_model_config(Path(__file__).parents[1] / "configs/models.toml")
    adapter = FakeAdapter(config.qwen, [ModelOutput(raw_answer="north")] * 4)
    result = run_inference(
        inputs=build_inference_inputs(data),
        adapters=[adapter],
        output_dir=tmp_path / "run",
        generation=config.generation,
        runtime=config.runtime,
        execution_mode="pilot",
    )
    model = evaluate_metrics(
        run_dir=result.output_dir,
        questions_csv=dataset_files["questions"],
        variants_csv=dataset_files["variants"],
    )["models"][0]
    assert model["paraphrase_invariance_rate"] == 0
    assert model["paraphrase_incomplete_group_count"] == 2
    assert model["inverse_pair_count"] == 0
    assert model["inverse_equivariance_rate"] is None


def test_mlflow_logs_all_metrics_existing_children_and_survives_failure(
    experiment, monkeypatch
):
    path = experiment["run_dir"] / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["tracking"].update(
        tracking_uri="http://localhost:5000",
        parent_run_id="parent",
        child_run_ids={
            m["model_id"]: f"child-{i}" for i, m in enumerate(metadata["models"])
        },
    )
    path.write_text(json.dumps(metadata))
    client = Mock()
    monkeypatch.setattr(
        "nlp_project.evaluation.original_accuracy.upload_results",
        Mock(return_value={"status": "already_uploaded"}),
    )
    monkeypatch.setattr(
        "nlp_project.evaluation.original_accuracy.create_tracking_client",
        lambda config: client,
    )
    for _ in range(2):
        result = evaluate_metrics(**experiment, log_mlflow=True)
        assert result["tracking"]["status"] == "complete"
    values = {
        (c.args[0], c.args[1]): c.args[2] for c in client.log_metric.call_args_list
    }
    assert values["child-0", "inverse_equivariance_rate"] == 1
    assert values["child-0", "inverse_both_correct_rate"] == 0
    client.create_run.assert_not_called()
    client.set_terminated.assert_not_called()
    assert all(c.args[0] == "parent" for c in client.log_artifact.call_args_list)
    client.log_metric.side_effect = TimeoutError("offline")
    result = evaluate_metrics(**experiment, log_mlflow=True)
    assert result["tracking"]["status"] == "error"
    assert (Path(result["output_dir"]) / "metrics.json").exists()
