"""Automatic postprocessing and recovery preserve inference results and IDs."""

from dataclasses import replace
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from test_dataset_loading import dataset_files as dataset_files
from test_upload import remote as remote
from nlp_project.__main__ import main
from nlp_project.evaluation.metrics import evaluate_metrics
from nlp_project.models.contracts import ModelOutput
from nlp_project.pipeline import run_experiment
from nlp_project.postprocess import complete_workflow
from nlp_project.tracking import TrackingConfig
from nlp_project.workflow_config import default_workflow_config
from nlp_project.workflow_state import load_workflow


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def workflow(tmp_path, dataset_files, monkeypatch, remote):
    calls = []
    scenario = {"partial": False, "interrupted": False}

    class Fake:
        def __init__(self, config, generation, runtime):
            self.config = config
            self.count = 0

        def load(self):
            calls.append("load")

        def generate(self, request):
            calls.append("generate")
            self.count += 1
            if self.config.model_id.startswith("Qwen") and self.count == 1:
                if scenario["interrupted"]:
                    raise KeyboardInterrupt("stop")
                if scenario["partial"]:
                    raise RuntimeError("one failed answer")
            return ModelOutput(raw_answer="4")

        def close(self):
            calls.append("close")

    monkeypatch.setattr("nlp_project.models.qwen.QwenAdapter", Fake)
    monkeypatch.setattr("nlp_project.models.internvl.InternVLAdapter", Fake)
    monkeypatch.setattr(
        "nlp_project.models.runner.create_tracking_client",
        lambda config: remote[0] if config.enabled else None,
    )
    monkeypatch.setattr(
        "nlp_project.postprocess.create_tracking_client", lambda config: remote[0]
    )
    monkeypatch.setattr(
        "nlp_project.evaluation.original_accuracy.create_tracking_client",
        lambda config: remote[0],
    )
    monkeypatch.delenv("CONFIG", raising=False)
    monkeypatch.delenv("EXPERIMENT_NAME", raising=False)
    monkeypatch.delenv("EXPERIMENT_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    remote[0].log_artifact.side_effect = lambda *args, **kwargs: calls.append("upload")

    def evaluate(**kwargs):
        assert kwargs["log_mlflow"] is False
        assert calls.count("close") >= 1
        calls.append("evaluation")
        return evaluate_metrics(**kwargs)

    monkeypatch.setattr("nlp_project.postprocess.evaluate_metrics", evaluate)
    args = dict(
        questions_csv=dataset_files["questions"],
        variants_csv=dataset_files["variants"],
        image_dir=dataset_files["images"],
        config_path=ROOT / "configs/models.toml",
        output_dir=tmp_path / "run",
        mode="pilot",
        postprocess=True,
        workflow_config=default_workflow_config(tmp_path),
        tracking=TrackingConfig(enabled=True, tracking_uri="http://localhost:5050"),
    )
    return args, calls, scenario


def test_success_runs_inference_evaluation_then_upload_and_finishes_parent_last(
    workflow, remote
):
    args, calls, _ = workflow
    result = run_experiment(**args)
    assert result.status == "complete"
    assert result.workflow_status == "complete"
    assert calls.index("evaluation") > max(
        i for i, value in enumerate(calls) if value == "close"
    )
    assert calls.index("upload") > calls.index("evaluation")
    state = load_workflow(result.output_dir)
    assert (
        state["inference"]["status"]
        == state["evaluation"]["status"]
        == state["upload"]["status"]
        == "complete"
    )
    parent = json.loads(result.metadata_path.read_text())["tracking"]["parent_run_id"]
    terminal = remote[0].set_terminated.call_args_list
    assert [call.kwargs["status"] for call in terminal if call.args[0] == parent] == [
        "FINISHED"
    ]
    assert terminal[-1].args[0] == parent
    assert remote[1][parent].data.tags["workflow_status"] == "complete"
    uploaded = [
        call
        for call in remote[0].log_artifact.call_args_list
        if call.kwargs.get("artifact_path", "").startswith("evaluation/metrics/")
    ]
    assert {Path(call.args[1]).name for call in uploaded} == {
        "metrics.json",
        "answers.jsonl",
        "groups.jsonl",
        "statistics.json",
        "statistics.html",
    }


def test_disabled_evaluation_still_publishes_raw_results(workflow, remote, monkeypatch):
    args, _, _ = workflow
    config = args["workflow_config"]
    args["workflow_config"] = replace(
        config, evaluation=replace(config.evaluation, enabled=False)
    )
    evaluate = Mock(side_effect=AssertionError("evaluation was disabled"))
    monkeypatch.setattr("nlp_project.postprocess.evaluate_metrics", evaluate)
    result = run_experiment(**args)
    assert result.workflow_status == "complete"
    assert load_workflow(result.output_dir)["evaluation"]["status"] == "disabled"
    evaluate.assert_not_called()
    assert not (result.output_dir / "evaluation").exists()
    # Recovery obeys the saved switch, not a changed current TOML default.
    assert complete_workflow(result.output_dir)["status"] == "complete"
    evaluate.assert_not_called()


def test_partial_inference_is_evaluated_and_uploaded_but_never_fully_successful(
    workflow, remote
):
    args, calls, scenario = workflow
    scenario["partial"] = True
    result = run_experiment(**args)
    state = load_workflow(result.output_dir)
    assert result.status == state["inference"]["status"] == "complete_with_errors"
    assert result.workflow_status == state["status"] == "failed"
    assert state["evaluation"]["status"] == state["upload"]["status"] == "complete"
    before = list(calls)
    assert complete_workflow(result.output_dir)["status"] == "failed"
    assert calls.count("generate") == before.count("generate")
    assert remote[0].set_terminated.call_args.kwargs["status"] == "FAILED"


def test_evaluation_failure_preserves_raw_files_and_can_be_retried(
    workflow, remote, monkeypatch
):
    args, calls, _ = workflow
    evaluate = Mock(side_effect=ValueError("bad evaluation rule"))
    monkeypatch.setattr("nlp_project.postprocess.evaluate_metrics", evaluate)
    result = run_experiment(**args)
    assert result.status == "complete"
    assert result.workflow_status == "failed"
    state = load_workflow(result.output_dir)
    assert state["evaluation"]["status"] == "error"
    assert "bad evaluation rule" in state["evaluation"]["error"]["message"]
    assert state["upload"]["status"] == "complete"
    assert remote[0].set_terminated.call_args.kwargs["status"] == "FAILED"
    original = {
        name: (result.output_dir / name).read_bytes()
        for name in ("results.jsonl", "configuration.json", "inputs/manifest.json")
    }
    before = list(calls)
    ids = json.loads(result.metadata_path.read_text())["tracking"]
    monkeypatch.setattr("nlp_project.postprocess.evaluate_metrics", evaluate_metrics)
    assert complete_workflow(result.output_dir)["status"] == "complete"
    assert calls.count("generate") == before.count("generate")
    assert all(
        (result.output_dir / name).read_bytes() == content
        for name, content in original.items()
    )
    after = json.loads(result.metadata_path.read_text())["tracking"]
    assert after["parent_run_id"] == ids["parent_run_id"]
    assert after["child_run_ids"] == ids["child_run_ids"]
    assert len(remote[1]) == 3
    assert remote[0].set_terminated.call_args.kwargs["status"] == "FINISHED"


def test_offline_server_does_not_prevent_local_evaluation_or_claim_success(
    workflow, remote, monkeypatch
):
    args, calls, _ = workflow
    monkeypatch.setattr(
        "nlp_project.models.runner.create_tracking_client",
        Mock(side_effect=TimeoutError("MLflow offline")),
    )
    remote[2].side_effect = TimeoutError("MLflow offline")
    result = run_experiment(**args)
    state = load_workflow(result.output_dir)
    assert result.status == "complete"
    assert result.workflow_status == "failed"
    assert state["evaluation"]["status"] == "complete"
    assert state["upload"]["status"] == "error"
    assert "MLflow offline" in state["upload"]["error"]["message"]
    assert (
        result.output_dir / state["evaluation"]["output_dir"] / "metrics.json"
    ).is_file()
    remote[0].create_run.assert_not_called()
    before = calls.count("generate")
    remote[2].side_effect = None
    assert complete_workflow(result.output_dir)["status"] == "complete"
    assert calls.count("generate") == before
    assert len(remote[1]) == 3


def test_failed_evaluation_upload_does_not_finish_parent_and_retry_reuses_ids(
    workflow, remote
):
    args, calls, _ = workflow

    def upload(run, path, artifact_path=None):
        if artifact_path and artifact_path.startswith("evaluation/metrics/"):
            raise TimeoutError("report upload failed")

    remote[0].log_artifact.side_effect = upload
    result = run_experiment(**args)
    assert result.workflow_status == "failed"
    state = load_workflow(result.output_dir)
    assert state["evaluation"]["status"] == "complete"
    assert state["upload"]["status"] == "error"
    parent = json.loads(result.metadata_path.read_text())["tracking"]["parent_run_id"]
    assert all(
        call.args[0] != parent for call in remote[0].set_terminated.call_args_list
    )
    generated = calls.count("generate")
    remote[0].log_artifact.side_effect = None
    assert complete_workflow(result.output_dir)["status"] == "complete"
    assert calls.count("generate") == generated
    assert len(remote[1]) == 3


def test_batch_cli_exit_code_and_upload_recovery_cover_whole_workflow(
    workflow, monkeypatch, capsys
):
    args, calls, _ = workflow
    monkeypatch.setattr(
        "nlp_project.postprocess.evaluate_metrics",
        Mock(side_effect=RuntimeError("evaluation unavailable")),
    )
    argv = [
        "--mode",
        "pilot",
        "--questions-csv",
        str(args["questions_csv"]),
        "--variants-csv",
        str(args["variants_csv"]),
        "--image-dir",
        str(args["image_dir"]),
        "--config",
        str(args["config_path"]),
        "--output-dir",
        str(args["output_dir"]),
        "--tracking-uri",
        "http://localhost:5050",
    ]
    assert main(argv, batch=True) == 1
    assert "Workflow failed" in capsys.readouterr().out
    snapshot = {
        name: (args["output_dir"] / name).read_bytes()
        for name in ("results.jsonl", "configuration.json", "workflow.json")
    }
    assert main(["--upload-results", str(args["output_dir"]), "--dry-run"]) == 0
    assert all(
        (args["output_dir"] / name).read_bytes() == content
        for name, content in snapshot.items()
    )
    generated = calls.count("generate")
    monkeypatch.setattr("nlp_project.postprocess.evaluate_metrics", evaluate_metrics)
    assert main(["--upload-results", str(args["output_dir"])]) == 0
    assert calls.count("generate") == generated


@pytest.mark.parametrize("failure", ["workflow_artifact", "parent_status"])
def test_late_publication_errors_are_not_reported_as_success(workflow, remote, failure):
    args, _, _ = workflow
    client, runs, _ = remote
    reports = []

    def upload(run, path, **kwargs):
        if Path(path).name == "workflow.json":
            reports.append(json.loads(Path(path).read_text()))
            if failure == "workflow_artifact":
                raise TimeoutError("status report upload failed")

    client.log_artifact.side_effect = upload
    if failure == "parent_status":
        failed = []

        def terminate(run, **kwargs):
            if run == "run-0" and not failed:
                failed.append(True)
                raise TimeoutError("terminal response lost")

        client.set_terminated.side_effect = terminate
    result = run_experiment(**args)
    assert result.workflow_status == "failed"
    assert load_workflow(result.output_dir)["upload"]["status"] == "error"
    assert runs["run-0"].data.tags["workflow_status"] == "failed"
    assert runs["run-0"].data.tags["upload_status"] == "error"
    assert client.set_terminated.call_args.kwargs["status"] == "FAILED"
    if failure == "parent_status":
        assert reports[-1]["status"] == "failed"
        assert reports[-1]["upload"]["status"] == "error"


def test_interrupted_inference_leaves_recoverable_status_and_results(workflow):
    args, _, scenario = workflow
    scenario["interrupted"] = True
    with pytest.raises(KeyboardInterrupt):
        run_experiment(**args)
    state = load_workflow(args["output_dir"])
    assert state["inference"]["status"] == state["status"] == "interrupted"
    assert state["evaluation"]["status"] == "pending"
    assert (args["output_dir"] / "results.jsonl").exists()
    resumed = complete_workflow(args["output_dir"])
    assert resumed["status"] == "interrupted"
    assert resumed["evaluation"]["status"] == resumed["upload"]["status"] == "complete"


def test_concurrent_recovery_is_rejected(workflow):
    args, _, _ = workflow
    result = run_experiment(**args)
    with (result.output_dir / ".workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="another process"):
            complete_workflow(result.output_dir)


@pytest.mark.parametrize("damage", ["missing", "invalid"])
def test_missing_workflow_state_cannot_fall_back_to_successful_raw_upload(
    workflow, remote, monkeypatch, capsys, damage
):
    args, _, _ = workflow
    monkeypatch.setattr(
        "nlp_project.postprocess.evaluate_metrics",
        Mock(side_effect=ValueError("failed evaluation")),
    )
    result = run_experiment(**args)
    assert result.workflow_status == "failed"
    path = result.output_dir / "workflow.json"
    if damage == "missing":
        path.unlink()
    else:
        path.write_text("{}")
    remote[0].set_terminated.reset_mock()
    remote[2].reset_mock()
    with pytest.raises(SystemExit) as error:
        main(["--upload-results", str(result.output_dir)])
    assert error.value.code == 2
    assert "workflow" in capsys.readouterr().err
    remote[0].set_terminated.assert_not_called()
    remote[2].assert_not_called()


def test_local_only_workflow_evaluates_without_constructing_mlflow_client(
    workflow, remote
):
    args, _, _ = workflow
    args["tracking"] = TrackingConfig()
    result = run_experiment(**args)
    state = load_workflow(result.output_dir)
    assert result.workflow_status == "complete"
    assert state["evaluation"]["status"] == "complete"
    assert state["upload"]["status"] == "disabled"
    remote[2].assert_not_called()


def test_resume_command_uses_saved_files_without_inference(workflow, tmp_path):
    args, _, _ = workflow
    args["tracking"] = TrackingConfig()
    result = run_experiment(**args)
    command = [
        sys.executable,
        "-m",
        "nlp_project.workflow_commands",
        "resume",
        "--run-dir",
        str(result.output_dir),
    ]
    completed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["upload"]["status"] == "disabled"


def test_statistics_settings_are_frozen_and_recovery_uses_saved_seed(workflow, remote):
    args, calls, _ = workflow
    config = args["workflow_config"]
    config = replace(
        config,
        evaluation=replace(
            config.evaluation, statistics=replace(config.evaluation.statistics, seed=19)
        ),
    )
    args["workflow_config"] = config
    result = run_experiment(**args)
    saved = json.loads((result.output_dir / "configuration.json").read_text())
    assert saved["experiment"]["evaluation"]["statistics"] == {
        "enabled": True,
        "seed": 19,
    }
    state = load_workflow(result.output_dir)
    report_path = (
        result.output_dir / state["evaluation"]["output_dir"] / "statistics.json"
    )
    original = report_path.read_bytes()
    assert json.loads(original)["bootstrap_seed"] == 19
    # The current file is not the source of recovery's statistical settings.
    config.source.write_text("[evaluation.statistics]\nenabled = false\nseed = 73\n")
    generated = calls.count("generate")
    assert complete_workflow(result.output_dir)["status"] == "complete"
    assert calls.count("generate") == generated
    assert report_path.read_bytes() == original


@pytest.mark.parametrize("failure", ["calculation", "upload"])
def test_statistics_failure_is_recoverable_without_inference(
    workflow, remote, monkeypatch, failure
):
    args, calls, _ = workflow
    import nlp_project.evaluation.statistics_report as reports

    calculate = reports.evaluate_hypotheses
    upload = remote[0].log_artifact.side_effect
    if failure == "calculation":
        monkeypatch.setattr(
            reports,
            "evaluate_hypotheses",
            Mock(side_effect=ValueError("statistical failure")),
        )
    else:

        def fail_html(run_id, path, artifact_path=None):
            if Path(path).name == "statistics.html":
                raise ConnectionError("statistical report upload failed")
            return upload(run_id, path, artifact_path=artifact_path)

        remote[0].log_artifact.side_effect = fail_html
    result = run_experiment(**args)
    assert result.workflow_status == "failed"
    state = load_workflow(result.output_dir)
    assert (
        state["evaluation" if failure == "calculation" else "upload"]["status"]
        == "error"
    )
    before = (result.output_dir / "results.jsonl").read_bytes()
    generated = calls.count("generate")
    monkeypatch.setattr(reports, "evaluate_hypotheses", calculate)
    remote[0].log_artifact.side_effect = upload
    assert complete_workflow(result.output_dir)["status"] == "complete"
    assert calls.count("generate") == generated
    assert (result.output_dir / "results.jsonl").read_bytes() == before
