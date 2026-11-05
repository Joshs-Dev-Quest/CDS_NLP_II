"""Runner tests use fake adapters and never import the inference stack."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from nlp_project.models.config import load_model_config
from nlp_project.models.contracts import InferenceInput, ModelOutput
from nlp_project.models.prompts import PROMPT_VERSION
from nlp_project.models.runner import run_inference
from nlp_project.data.schema import PerturbationType


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def model_config():
    return load_model_config(ROOT / "configs/models.toml")


@pytest.fixture
def inputs(tmp_path):
    return (
        InferenceInput(
            original_question_id="q1",
            map_id="m1",
            question="Original?",
            image_path=tmp_path / "image.png",
        ),
        InferenceInput(
            original_question_id="q1",
            map_id="m1",
            variant_id="v1",
            perturbation_type=PerturbationType.PARAPHRASE,
            question="Variant?",
            image_path=tmp_path / "image.png",
        ),
    )


class FakeAdapter:
    def __init__(self, config, outputs):
        self.config = config
        self.outputs = outputs
        self.loaded = False
        self.load_calls = 0
        self.close_calls = 0
        self.requests = []

    def load(self):
        self.load_calls += 1
        self.loaded = True

    def generate(self, request):
        assert self.loaded
        self.requests.append(request)
        result = self.outputs[len(self.requests) - 1]
        if isinstance(result, Exception):
            raise result
        return result

    def close(self):
        self.close_calls += 1
        self.loaded = False


def run(tmp_path, model_config, inputs, adapters):
    return run_inference(
        inputs=inputs,
        adapters=adapters,
        output_dir=tmp_path / "run-001",
        generation=model_config.generation,
        runtime=model_config.runtime,
    )


def read_results(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_runs_both_models_once_per_shared_input_and_writes_manifest(
    tmp_path, model_config, inputs
):
    qwen = FakeAdapter(
        model_config.qwen, [ModelOutput(raw_answer="A"), ModelOutput(raw_answer="B")]
    )
    intern = FakeAdapter(
        model_config.internvl,
        [ModelOutput(raw_answer="C"), ModelOutput(raw_answer="D")],
    )
    summary = run(tmp_path, model_config, inputs, (qwen, intern))
    rows = read_results(summary.results_path)
    manifest = json.loads(summary.metadata_path.read_text())
    assert summary.status == "complete"
    assert summary.result_count == 4
    assert summary.error_count == 0
    assert [(row["model_id"], row["input_id"]) for row in rows] == [
        (model_config.qwen.model_id, item.input_id) for item in inputs
    ] + [(model_config.internvl.model_id, item.input_id) for item in inputs]
    assert [row["raw_answer"] for row in rows] == ["A", "B", "C", "D"]
    assert qwen.requests == intern.requests == list(inputs)
    assert qwen.load_calls == intern.load_calls == 1
    assert qwen.close_calls == intern.close_calls == 1
    assert manifest["input_count"] == 2
    assert manifest["result_count"] == 4
    assert manifest["prompt_version"] == PROMPT_VERSION
    assert manifest["generation"]["do_sample"] is False
    assert manifest["models"][0]["revision"] == model_config.qwen.revision
    assert manifest["models"][1]["revision"] == model_config.internvl.revision


def test_records_missing_raw_answers_and_generation_errors(
    tmp_path, model_config, inputs
):
    qwen = FakeAdapter(
        model_config.qwen,
        [ModelOutput(raw_answer=" \n"), RuntimeError("generation unavailable")],
    )
    intern = FakeAdapter(
        model_config.internvl,
        [ModelOutput(raw_answer="  Answer.\n"), ModelOutput(raw_answer="")],
    )
    summary = run(tmp_path, model_config, inputs, (qwen, intern))
    rows = read_results(summary.results_path)
    assert [row["status"] for row in rows] == ["missing", "error", "success", "missing"]
    assert rows[0]["raw_answer"] == " \n"
    assert rows[1]["raw_answer"] is None
    assert rows[1]["error_type"] == "RuntimeError"
    assert rows[1]["error_message"] == "generation unavailable"
    assert rows[2]["raw_answer"] == "  Answer.\n"
    assert rows[0]["image_path"] == rows[2]["image_path"]
    assert rows[0]["input_id"] == rows[2]["input_id"]
    assert "reference_answer" not in rows[0]
    assert summary.status == "complete_with_errors"
    assert summary.error_count == 1


def test_model_load_failure_is_recorded_for_each_input_and_other_model_runs(
    tmp_path, model_config, inputs
):
    failed = FakeAdapter(model_config.qwen, [])
    failed.load = Mock(side_effect=OSError("checkpoint missing"))
    working = FakeAdapter(
        model_config.internvl, [ModelOutput(raw_answer="ok") for _ in inputs]
    )
    summary = run(tmp_path, model_config, inputs, (failed, working))
    rows = read_results(summary.results_path)
    assert [row["status"] for row in rows] == ["error", "error", "success", "success"]
    assert [row["error_type"] for row in rows[:2]] == ["OSError", "OSError"]
    assert [row["error_message"] for row in rows[:2]] == ["checkpoint missing"] * 2
    assert failed.requests == []
    assert failed.close_calls == 1
    assert working.requests == list(inputs)
    assert summary.result_count == 4
    assert summary.error_count == 2


def test_rejects_existing_run_directory_before_loading(tmp_path, model_config, inputs):
    output = tmp_path / "run-001"
    output.mkdir()
    adapters = (
        FakeAdapter(model_config.qwen, []),
        FakeAdapter(model_config.internvl, []),
    )
    with pytest.raises(FileExistsError):
        run(tmp_path, model_config, inputs, adapters)
    assert [adapter.load_calls for adapter in adapters] == [0, 0]


@pytest.mark.parametrize("bad_adapters", ["wrong_count", "wrong_models"])
def test_rejects_bad_model_pair_before_creating_output(
    tmp_path, model_config, inputs, bad_adapters
):
    adapters = ()
    if bad_adapters == "wrong_models":
        adapters = (
            FakeAdapter(model_config.qwen, []),
            FakeAdapter(model_config.qwen, []),
        )
    with pytest.raises(ValueError, match="adapter"):
        run(tmp_path, model_config, inputs, adapters)
    assert not (tmp_path / "run-001").exists()


def test_runner_accepts_the_immutable_input_tuple(tmp_path, model_config, inputs):
    assert isinstance(inputs, tuple)
    adapters = (
        FakeAdapter(model_config.qwen, [ModelOutput(raw_answer="Q")] * len(inputs)),
        FakeAdapter(model_config.internvl, [ModelOutput(raw_answer="I")] * len(inputs)),
    )
    summary = run(tmp_path, model_config, inputs, adapters)
    assert summary.result_count == 2 * len(inputs)
