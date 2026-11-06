"""Local files remain authoritative; MLflow is entirely mocked."""

import json
from pathlib import Path
import signal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_model_runner import FakeAdapter
from test_model_runner import inputs as inputs, model_config as model_config
from nlp_project.models.contracts import ModelOutput
from nlp_project.models.runner import run_inference
from nlp_project.tracking import TrackingConfig


@pytest.fixture
def client(monkeypatch):
    client = Mock()
    client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="exp")
    client.create_run.side_effect = [
        SimpleNamespace(info=SimpleNamespace(run_id=name))
        for name in ("parent", "qwen", "internvl")
    ]
    monkeypatch.setattr(
        "nlp_project.models.runner.create_tracking_client", lambda config: client
    )
    return client


def execute(tmp_path, model_config, inputs, adapters):
    return run_inference(
        inputs=inputs,
        adapters=adapters,
        output_dir=tmp_path / "run",
        generation=model_config.generation,
        runtime=model_config.runtime,
        execution_mode="pilot",
        tracking=TrackingConfig(
            enabled=True, tracking_uri="http://localhost:5050", run_name="pilot-001"
        ),
    )


def pair(config, inputs):
    return tuple(
        FakeAdapter(
            model, [ModelOutput(raw_answer="ok", hit_token_limit=False)] * len(inputs)
        )
        for model in (config.qwen, config.internvl)
    )


def test_hierarchy_provenance_metrics_and_exact_final_artifacts(
    tmp_path, model_config, inputs, client, monkeypatch
):
    monkeypatch.setenv("SLURM_JOB_ID", "1234")
    monkeypatch.setattr(
        "nlp_project.models.runner._git_provenance",
        lambda: {"git_revision": "a" * 40, "git_dirty": False},
    )
    artifacts = {}
    client.log_artifact.side_effect = lambda run_id, path: artifacts.update(
        {Path(path).name: Path(path).read_bytes()}
    )
    adapters = pair(model_config, inputs)
    original_load = adapters[0].load

    def check_ids_before_load():
        state = json.loads((tmp_path / "run/metadata.json").read_text())["tracking"]
        assert state["parent_run_id"] == "parent"
        assert state["child_run_ids"] == {
            model_config.qwen.model_id: "qwen",
            model_config.internvl.model_id: "internvl",
        }
        original_load()

    adapters[0].load = check_ids_before_load
    adapters[0].outputs[0] = ModelOutput(
        raw_answer="ok", generated_tokens=10, hit_token_limit=True
    )
    summary = execute(tmp_path, model_config, inputs, adapters)
    meta = json.loads(summary.metadata_path.read_text())
    creates = client.create_run.call_args_list
    assert len(creates) == 3
    assert creates[0].kwargs["tags"]["mlflow.runName"] == "pilot-001"
    assert creates[1].kwargs["tags"]["mlflow.parentRunId"] == "parent"
    assert creates[2].kwargs["tags"]["mlflow.parentRunId"] == "parent"
    assert creates[1].kwargs["tags"]["slurm_job_id"] == "1234"
    assert creates[1].kwargs["tags"]["git_revision"] == "a" * 40
    params = {
        (c.args[0], c.args[1]): c.args[2] for c in client.log_param.call_args_list
    }
    assert params["qwen", "revision"] == model_config.qwen.revision
    assert params["internvl", "preprocessing.image_size"] == "448"
    assert params["qwen", "generation.do_sample"] == "false"
    assert params["parent", "runtime.dtype"] == model_config.runtime.dtype
    assert params["parent", "input_sha256"] == meta["input_sha256"]
    assert len(params["parent", "prompt_sha256"]) == 64
    metrics = {
        (c.args[0], c.args[1]): c.args[2] for c in client.log_metric.call_args_list
    }
    assert metrics["parent", "result_count"] == 4
    assert metrics["qwen", "token_limit_hits"] == 1
    assert metrics["internvl", "token_limit_observations"] == 2
    assert metrics["qwen", "runtime_seconds"] >= metrics["qwen", "load_seconds"] >= 0
    assert {
        c.args[0]: c.kwargs["status"] for c in client.set_terminated.call_args_list
    } == {"parent": "FINISHED", "qwen": "FINISHED", "internvl": "FINISHED"}
    assert meta["tracking"]["status"] == "complete"
    for name in ("configuration.json", "results.jsonl", "metadata.json"):
        assert artifacts[name] == (summary.output_dir / name).read_bytes()
    config = json.loads(artifacts["configuration.json"])
    assert config["prompt_instruction"] == meta["prompt_instruction"]
    assert config["models"][0]["preprocessing"] == meta["models"][0]["preprocessing"]


@pytest.mark.parametrize("failure", ["load", "generation", "missing", "close"])
def test_partial_failure_marks_affected_child_and_parent_failed(
    tmp_path, model_config, inputs, client, failure
):
    adapters = pair(model_config, inputs)
    if failure == "load":
        adapters[0].load = Mock(side_effect=RuntimeError("load failed"))
    elif failure == "generation":
        adapters[0].outputs[0] = RuntimeError("generation failed")
    elif failure == "missing":
        adapters[0].outputs[0] = ModelOutput(raw_answer=" \n")
    else:
        adapters[0].close = Mock(side_effect=RuntimeError("close failed"))
    summary = execute(tmp_path, model_config, inputs, adapters)
    assert summary.status == "complete_with_errors"
    assert len(summary.results_path.read_text().splitlines()) == 4
    assert adapters[1].close_calls == 1
    assert {
        c.args[0]: c.kwargs["status"] for c in client.set_terminated.call_args_list
    } == {"parent": "FAILED", "qwen": "FAILED", "internvl": "FINISHED"}
    metrics = {
        (c.args[0], c.args[1]): c.args[2] for c in client.log_metric.call_args_list
    }
    assert metrics["qwen", "missing_count"] == int(failure == "missing")
    assert metrics["qwen", "error_count"] == (
        2 if failure == "load" else int(failure == "generation")
    )
    assert metrics["qwen", "close_error_count"] == int(failure == "close")


@pytest.mark.parametrize("failure", ["interrupt", "sigterm", "write"])
def test_interruption_or_fatal_write_closes_model_and_finalizes_runs(
    tmp_path, model_config, inputs, client, monkeypatch, failure
):
    adapters = pair(model_config, inputs)
    generate = adapters[0].generate
    calls = 0
    original_handler = signal.getsignal(signal.SIGTERM)

    def interrupt(request):
        nonlocal calls
        calls += 1
        if calls == 2:
            if failure == "sigterm":
                signal.raise_signal(signal.SIGTERM)
            raise KeyboardInterrupt()
        return generate(request)

    if failure == "write":
        monkeypatch.setattr(
            "nlp_project.models.runner._json_line",
            Mock(side_effect=["fingerprint", OSError("disk full")]),
        )
    else:
        adapters[0].generate = interrupt
    with pytest.raises(OSError if failure == "write" else KeyboardInterrupt):
        execute(tmp_path, model_config, inputs, adapters)
    meta = json.loads((tmp_path / "run/metadata.json").read_text())
    assert meta["status"] == ("failed" if failure == "write" else "interrupted")
    assert meta["result_count"] == (0 if failure == "write" else 1)
    assert adapters[0].close_calls == 1
    assert adapters[1].load_calls == 0
    assert signal.getsignal(signal.SIGTERM) == original_handler
    states = {
        c.args[0]: c.kwargs["status"] for c in client.set_terminated.call_args_list
    }
    assert states["parent"] == ("FAILED" if failure == "write" else "KILLED")
    assert states["qwen"] == states["parent"]
    assert states["internvl"] == "KILLED"


@pytest.mark.parametrize(
    "operation", ["get_experiment_by_name", "create_run", "log_metric", "log_artifact"]
)
def test_tracking_failure_preserves_local_results(
    tmp_path, model_config, inputs, client, operation
):
    getattr(client, operation).side_effect = ConnectionError("laptop unreachable")
    summary = execute(tmp_path, model_config, inputs, pair(model_config, inputs))
    assert summary.status == "complete"
    assert len(summary.results_path.read_text().splitlines()) == 4
    meta = json.loads(summary.metadata_path.read_text())
    assert meta["tracking"]["status"] == "error"
    assert meta["tracking"]["errors"][0]["operation"] == operation
    assert (summary.output_dir / "configuration.json").exists()


def test_existing_experiment_is_reused_and_new_experiment_is_created(
    tmp_path, model_config, inputs, client
):
    client.get_experiment_by_name.return_value = None
    client.create_experiment.return_value = "new-exp"
    execute(tmp_path, model_config, inputs, pair(model_config, inputs))
    client.create_experiment.assert_called_once_with("map-vqa-robustness")
    assert client.create_run.call_args_list[0].args == ("new-exp",)


def test_missing_client_fails_before_output_or_model_load(
    tmp_path, model_config, inputs, monkeypatch
):
    monkeypatch.setattr(
        "nlp_project.models.runner.create_tracking_client",
        Mock(side_effect=ValueError("install --group tracking")),
    )
    adapters = pair(model_config, inputs)
    with pytest.raises(ValueError, match="--group tracking"):
        execute(tmp_path, model_config, inputs, adapters)
    assert not (tmp_path / "run").exists()
    assert all(adapter.load_calls == 0 for adapter in adapters)


def test_child_creation_failure_retains_parent_id_and_local_results(
    tmp_path, model_config, inputs, client
):
    client.create_run.side_effect = [
        SimpleNamespace(info=SimpleNamespace(run_id="known-parent")),
        ConnectionError("connection lost"),
    ]
    summary = execute(tmp_path, model_config, inputs, pair(model_config, inputs))
    state = json.loads(summary.metadata_path.read_text())["tracking"]
    assert state["parent_run_id"] == "known-parent"
    assert state["child_run_ids"] == {}
    assert state["status"] == "error"
    assert summary.result_count == 4
