"""Accuracy tests use saved fake-adapter results and mocked tracking."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from test_dataset_loading import dataset_files as dataset_files
from test_model_runner import FakeAdapter
from nlp_project.data.loader import load_dataset
from nlp_project.models.inputs import build_inference_inputs
from nlp_project.models.config import load_model_config
from nlp_project.models.contracts import ModelOutput
from nlp_project.models.runner import run_inference
from nlp_project.evaluation.original_accuracy import (
    evaluate_original_accuracy,
    normalize_answer,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def saved(tmp_path, dataset_files):
    dataset = load_dataset(
        dataset_files["questions"], dataset_files["variants"], dataset_files["images"]
    )
    config = load_model_config(ROOT / "configs/models.toml")
    inputs = build_inference_inputs(dataset)
    qwen = FakeAdapter(
        config.qwen,
        [
            ModelOutput(raw_answer="  SOUTHWEST!  "),
            ModelOutput(raw_answer="wrong variant"),
            ModelOutput(raw_answer="wrong original"),
            ModelOutput(raw_answer="4"),
        ],
    )
    intern = FakeAdapter(
        config.internvl,
        [
            ModelOutput(raw_answer="Southwest"),
            ModelOutput(raw_answer="wrong variant"),
            ModelOutput(raw_answer="4.00"),
            ModelOutput(raw_answer="wrong variant"),
        ],
    )
    result = run_inference(
        inputs=inputs,
        adapters=(qwen, intern),
        output_dir=tmp_path / "run",
        generation=config.generation,
        runtime=config.runtime,
        execution_mode="pilot",
    )
    return result.output_dir, dataset_files["questions"], qwen, intern


def evaluate(saved, **kwargs):
    return evaluate_original_accuracy(
        run_dir=saved[0], questions_csv=saved[1], **kwargs
    )


def test_per_model_accuracy_counts_originals_only_and_preserves_run(saved):
    before = {
        name: (saved[0] / name).read_bytes()
        for name in ("metadata.json", "configuration.json", "results.jsonl")
    }
    result = evaluate(saved)
    qwen, intern = result["models"]
    assert qwen["original_accuracy"] == 0.5
    assert qwen["original_correct_count"] == 1
    assert intern["original_accuracy"] == 1.0
    assert intern["original_correct_count"] == 2
    assert qwen["original_count"] == intern["original_count"] == 2
    assert saved[2].load_calls == saved[3].load_calls == 1
    assert result["tracking"]["status"] == "disabled"
    assert {name: (saved[0] / name).read_bytes() for name in before} == before
    rows = [
        json.loads(line)
        for line in (Path(result["output_dir"]) / "originals.jsonl")
        .read_text()
        .splitlines()
    ]
    assert len(rows) == 4
    assert rows[0]["raw_answer"] == "  SOUTHWEST!  "
    assert rows[0]["normalized_answer"] == "southwest"
    assert rows[0]["reference_answer"] == "Southwest"


@pytest.mark.parametrize("status", ["missing", "error", "unrecorded"])
def test_missing_error_and_absent_originals_stay_in_denominator(saved, status):
    directory = saved[0]
    rows = [
        json.loads(line)
        for line in (directory / "results.jsonl").read_text().splitlines()
    ]
    metadata = json.loads((directory / "metadata.json").read_text())
    if status == "unrecorded":
        rows.pop(0)
        metadata["status"] = "interrupted"
        metadata["result_count"] -= 1
        metadata["models"][0]["result_count"] -= 1
    else:
        rows[0].update(status=status, raw_answer=None if status == "error" else " \n")
    (directory / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    (directory / "metadata.json").write_text(json.dumps(metadata))
    result = evaluate(saved)["models"][0]
    assert result["original_count"] == 2
    assert result["original_accuracy"] == 0.0
    key = (
        "original_unrecorded_count"
        if status == "unrecorded"
        else f"original_{status}_count"
    )
    assert result[key] == 1


@pytest.mark.parametrize(
    "left,right,kind,match",
    [
        ("North-Dakota!", "north dakota", "Single Entity", True),
        ("No.", "false", "Boolean", True),
        ("４", "4.0", "Counting", True),
        ("-2", "2", "Counting", False),
        ("1.5", "15", "Counting", False),
        (".5", "5", "Counting", False),
        ("The answer is Southwest.", "Southwest", "Single Entity", False),
        ("Alpha, Beta", "Beta, Alpha", "Listing", False),
    ],
)
def test_comparison_is_conservative_and_versioned(left, right, kind, match):
    assert (normalize_answer(left, kind) == normalize_answer(right, kind)) == match


def test_repeat_local_evaluation_has_stable_files_and_timestamp(saved):
    first = evaluate(saved)
    path = Path(first["output_dir"]) / "metrics.json"
    contents = path.read_bytes()
    assert evaluate(saved)["output_dir"] == first["output_dir"]
    assert path.read_bytes() == contents


def test_smoke_uses_only_the_first_original(saved):
    directory = saved[0]
    metadata = json.loads((directory / "metadata.json").read_text())
    rows = [
        json.loads(line)
        for line in (directory / "results.jsonl").read_text().splitlines()
    ]
    first_input = rows[0]["input_id"]
    rows = [row for row in rows if row["input_id"] == first_input]
    metadata.update(execution_mode="smoke", input_count=1, result_count=len(rows))
    for model in metadata["models"]:
        model["result_count"] = 1
    (directory / "metadata.json").write_text(json.dumps(metadata))
    (directory / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    result = evaluate(saved)
    assert all(model["original_count"] == 1 for model in result["models"])
    assert all(model["original_accuracy"] == 1 for model in result["models"])


@pytest.mark.parametrize(
    "problem", ["duplicate", "changed_question", "unknown_id", "running"]
)
def test_invalid_or_mismatched_results_are_rejected(saved, problem):
    directory = saved[0]
    rows = [
        json.loads(line)
        for line in (directory / "results.jsonl").read_text().splitlines()
    ]
    if problem == "duplicate":
        rows.append(rows[0])
    elif problem == "changed_question":
        rows[0]["question"] = "Other question?"
    elif problem == "unknown_id":
        rows[0]["original_question_id"] = "unknown"
    else:
        metadata = json.loads((directory / "metadata.json").read_text())
        metadata["status"] = "running"
        (directory / "metadata.json").write_text(json.dumps(metadata))
    (directory / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    with pytest.raises(ValueError):
        evaluate(saved)
    assert not (directory / "evaluation").exists()


@pytest.fixture
def tracking(saved, monkeypatch):
    metadata = json.loads((saved[0] / "metadata.json").read_text())
    state = metadata["tracking"]
    state.update(
        tracking_uri="http://localhost:5000",
        parent_run_id="parent",
        child_run_ids={
            saved[2].config.model_id: "qwen",
            saved[3].config.model_id: "intern",
        },
    )
    (saved[0] / "metadata.json").write_text(json.dumps(metadata))
    upload = Mock(return_value={"status": "already_uploaded"})
    client = Mock()
    monkeypatch.setattr(
        "nlp_project.evaluation.original_accuracy.upload_results", upload
    )
    monkeypatch.setattr(
        "nlp_project.evaluation.original_accuracy.create_tracking_client",
        lambda config: client,
    )
    return client, upload


def test_metrics_are_logged_to_existing_children_and_artifacts_to_parent(
    saved, tracking
):
    client, upload = tracking
    result = evaluate(saved, log_mlflow=True, tracking_uri="http://localhost:5000")
    assert result["tracking"]["status"] == "complete"
    upload.assert_called_once_with(saved[0], tracking_uri="http://localhost:5000")
    metrics = {
        (call.args[0], call.args[1]): call.args[2]
        for call in client.log_metric.call_args_list
    }
    assert metrics["qwen", "original_accuracy"] == 0.5
    assert metrics["intern", "original_accuracy"] == 1.0
    assert metrics["qwen", "original_count"] == 2
    assert all(call.args[0] == "parent" for call in client.log_artifact.call_args_list)
    client.create_run.assert_not_called()
    client.set_terminated.assert_not_called()
    assert saved[2].load_calls == saved[3].load_calls == 1


def test_tracking_failure_keeps_local_accuracy_and_can_be_retried(saved, tracking):
    client, _ = tracking
    client.log_metric.side_effect = TimeoutError("offline")
    result = evaluate(saved, log_mlflow=True)
    assert result["tracking"]["status"] == "error"
    assert result["models"][0]["original_accuracy"] == 0.5
    assert (Path(result["output_dir"]) / "metrics.json").exists()
    client.log_metric.side_effect = None
    assert evaluate(saved, log_mlflow=True)["tracking"]["status"] == "complete"


def test_base_upload_failure_is_reported_separately(saved, tracking):
    client, upload = tracking
    upload.return_value = {"status": "error", "errors": ["offline"]}
    result = evaluate(saved, log_mlflow=True)
    assert result["tracking"]["status"] == "error"
    client.log_metric.assert_not_called()
