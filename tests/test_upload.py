"""Saved-result recovery uses fake inference and an in-memory MLflow mock."""

import fcntl
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_model_runner import inputs as inputs, model_config as model_config
from test_runner_tracking import pair
from nlp_project.__main__ import main
from nlp_project.models.runner import run_inference
from nlp_project.tracking import TrackingConfig, create_tracking_client, network_policy
from nlp_project.upload import upload_results


@pytest.fixture
def saved(tmp_path, model_config, inputs):
    result = run_inference(
        inputs=inputs,
        adapters=pair(model_config, inputs),
        output_dir=tmp_path / "saved",
        generation=model_config.generation,
        runtime=model_config.runtime,
    )
    return result.output_dir


@pytest.fixture
def remote(monkeypatch):
    runs = {}
    client = Mock()
    client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="exp")

    def create(experiment_id, tags, **kwargs):
        run_id = f"run-{len(runs)}"
        run = SimpleNamespace(
            info=SimpleNamespace(run_id=run_id, experiment_id=experiment_id),
            data=SimpleNamespace(params={}, tags=tags.copy()),
        )
        runs[run_id] = run
        return run

    client.create_run.side_effect = create
    client.get_run.side_effect = runs.__getitem__
    client.log_param.side_effect = lambda run, key, value, **kw: runs[
        run
    ].data.params.update({key: value})
    client.set_tag.side_effect = lambda run, key, value, **kw: runs[
        run
    ].data.tags.update({key: value})

    def search(ids, filter_string, **kwargs):
        identity = filter_string.split("'")[1]
        role = filter_string.split("'")[3]
        return [
            r
            for r in runs.values()
            if r.data.tags.get("tracking_execution_id") == identity
            and r.data.tags.get("tracking_role") == role
        ]

    client.search_runs.side_effect = search
    factory = Mock(return_value=client)
    monkeypatch.setattr("nlp_project.upload.create_tracking_client", factory)
    return client, runs, factory


def upload(saved, **kwargs):
    return upload_results(saved, tracking_uri="http://localhost:5050", **kwargs)


def test_repeated_upload_is_noop_without_models_or_client(saved, remote, monkeypatch):
    client, runs, factory = remote
    raw = (saved / "results.jsonl").read_bytes()
    config = (saved / "configuration.json").read_bytes()
    monkeypatch.setattr(
        "nlp_project.models.qwen.QwenAdapter",
        Mock(side_effect=AssertionError("loaded model")),
    )
    monkeypatch.setattr(
        "nlp_project.models.internvl.InternVLAdapter",
        Mock(side_effect=AssertionError("loaded model")),
    )
    assert upload(saved)["status"] == "uploaded"
    assert len(runs) == 3
    first_metadata = (saved / "metadata.json").read_bytes()
    client.reset_mock()
    factory.reset_mock()
    assert upload(saved)["status"] == "already_uploaded"
    factory.assert_not_called()
    assert not client.mock_calls
    assert (saved / "metadata.json").read_bytes() == first_metadata
    assert (saved / "results.jsonl").read_bytes() == raw
    assert (saved / "configuration.json").read_bytes() == config


@pytest.mark.parametrize("operation", ["log_param", "log_metric", "log_artifact"])
def test_retry_uses_saved_ids_and_completes_failed_upload(saved, remote, operation):
    client, runs, _ = remote
    normal = getattr(client, operation).side_effect
    getattr(client, operation).side_effect = TimeoutError("offline")
    assert upload(saved)["status"] == "error"
    original_ids = set(runs)
    getattr(client, operation).side_effect = normal
    assert upload(saved)["status"] == "uploaded"
    assert original_ids <= set(runs)
    assert len(runs) == 3
    assert json.loads((saved / "metadata.json").read_text())["status"] == "complete"
    assert upload(saved)["status"] == "already_uploaded"


@pytest.mark.parametrize("lost_role", ["parent", "model-0", "model-1"])
def test_lost_create_response_is_reconciled_by_uuid_without_duplicates(
    saved, remote, lost_role
):
    client, runs, _ = remote
    normal = client.create_run.side_effect

    def lost_response(experiment_id, tags, **kwargs):
        run = normal(experiment_id, tags, **kwargs)
        if tags["tracking_role"] == lost_role:
            raise TimeoutError("server created run; response lost")
        return run

    client.create_run.side_effect = lost_response
    assert upload(saved)["status"] == "error"
    client.create_run.side_effect = normal
    assert upload(saved)["status"] == "uploaded"
    assert len(runs) == 3


def test_missing_receipt_retries_same_runs_after_unacknowledged_final_upload(
    saved, remote
):
    client, runs, _ = remote
    upload(saved)
    (saved / ".mlflow-upload.json").unlink()
    assert upload(saved)["status"] == "uploaded"
    assert len(runs) == 3


def test_replayed_metrics_and_end_times_use_original_finish_timestamp(saved, remote):
    client, _, _ = remote
    upload(saved)
    timestamps = {call.kwargs["timestamp"] for call in client.log_metric.call_args_list}
    end_times = {
        call.kwargs["end_time"] for call in client.set_terminated.call_args_list
    }
    assert timestamps == end_times
    assert len(timestamps) == 1
    client.reset_mock()
    (saved / ".mlflow-upload.json").unlink()
    upload(saved)
    assert {
        call.kwargs["timestamp"] for call in client.log_metric.call_args_list
    } == timestamps
    assert all(call.kwargs["step"] == 0 for call in client.log_metric.call_args_list)


def test_artifact_timeout_is_bounded_and_environment_restored(saved, remote):
    client, _, _ = remote
    before = dict(os.environ)

    def timeout(*args):
        assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "2"
        assert os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] == "0"
        raise TimeoutError("upload unavailable")

    client.log_artifact.side_effect = timeout
    assert upload(saved, timeout_seconds=2)["status"] == "error"
    assert client.log_artifact.call_count == 1
    assert dict(os.environ) == before


def test_dry_run_does_not_write_or_construct_client(saved, remote):
    _, _, factory = remote
    before = {p.name: p.read_bytes() for p in saved.iterdir()}
    assert upload(saved, dry_run=True)["status"] == "validated"
    factory.assert_not_called()
    assert {p.name: p.read_bytes() for p in saved.iterdir()} == before


@pytest.mark.parametrize("damage", ["running", "schema", "count", "config", "missing"])
def test_invalid_saved_run_fails_before_remote_calls(saved, remote, damage):
    _, _, factory = remote
    meta = json.loads((saved / "metadata.json").read_text())
    if damage == "running":
        meta["status"] = "running"
    elif damage == "schema":
        meta["schema_version"] = 1
    elif damage == "count":
        meta["result_count"] += 1
    elif damage == "config":
        meta["runtime"]["dtype"] = "changed"
    else:
        (saved / "results.jsonl").unlink()
    (saved / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises((ValueError, OSError)):
        upload(saved)
    factory.assert_not_called()


def test_concurrent_upload_is_rejected(saved, remote):
    with (saved / ".upload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="another upload"):
            upload(saved)


def test_wrong_backend_does_not_replace_saved_ids(saved, remote):
    client, runs, _ = remote
    upload(saved)
    ids = json.loads((saved / "metadata.json").read_text())["tracking"]["child_run_ids"]
    runs["run-0"].data.tags["tracking_execution_id"] = "different"
    with pytest.raises(ValueError, match="does not match"):
        upload_results(saved, tracking_uri="http://localhost:15000")
    assert len(runs) == 3
    assert (
        json.loads((saved / "metadata.json").read_text())["tracking"]["child_run_ids"]
        == ids
    )


def test_cli_upload_success_failure_and_dry_run(saved, remote, capsys):
    args = ["--upload-results", str(saved), "--tracking-uri", "http://localhost:5050"]
    assert main(args + ["--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "validated"
    remote[0].get_experiment_by_name.side_effect = TimeoutError("offline")
    assert main(args) == 1
    remote[0].get_experiment_by_name.side_effect = None
    assert main(args) == 0
    assert main(args) == 0


@pytest.mark.parametrize("selection", ["flag", "environment"])
def test_cli_recovery_keeps_saved_experiment_with_conflicting_defaults(
    saved, remote, tmp_path, monkeypatch, capsys, selection
):
    client, runs, _ = remote
    client.log_artifact.side_effect = TimeoutError("offline")
    assert upload(saved, experiment_name="map-vqa-test")["status"] == "error"
    before = json.loads((saved / "metadata.json").read_text())["tracking"]
    client.log_artifact.side_effect = None
    client.create_run.reset_mock()
    workflow = tmp_path / "workflow.toml"
    workflow.write_text(
        '[mlflow]\nexperiment = "map-vqa"\ntracking_uri = "http://localhost:5050"\n'
    )
    monkeypatch.setenv("EXPERIMENT_NAME", "another-experiment")
    if selection == "flag":
        args = ["--workflow-config", str(workflow)]
    else:
        monkeypatch.setenv("CONFIG", str(workflow))
        args = []
    args += ["--upload-results", str(saved)]

    assert main(args + ["--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["tracking"]["experiment_name"] == "map-vqa-test"
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "uploaded"
    after = json.loads((saved / "metadata.json").read_text())["tracking"]
    assert after["experiment_name"] == "map-vqa-test"
    assert after["parent_run_id"] == before["parent_run_id"]
    assert after["child_run_ids"] == before["child_run_ids"]
    assert len(runs) == 3
    client.create_run.assert_not_called()


def test_cli_recovery_rejects_explicit_change_of_existing_experiment(
    saved, remote, capsys
):
    assert upload(saved, experiment_name="map-vqa-test")["status"] == "uploaded"
    before = (saved / "metadata.json").read_bytes()
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--upload-results",
                str(saved),
                "--experiment-name",
                "another-experiment",
                "--dry-run",
            ]
        )
    assert error.value.code == 2
    assert "cannot change experiment name" in capsys.readouterr().err
    assert (saved / "metadata.json").read_bytes() == before


def test_cli_initial_upload_accepts_explicit_experiment_name(saved, capsys):
    assert (
        main(
            [
                "--upload-results",
                str(saved),
                "--tracking-uri",
                "http://localhost:5050",
                "--experiment-name",
                "explicit-experiment",
                "--dry-run",
            ]
        )
        == 0
    )
    assert (
        json.loads(capsys.readouterr().out)["tracking"]["experiment_name"]
        == "explicit-experiment"
    )


def test_network_limits_override_and_restore_environment_on_timeout(monkeypatch):
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "999")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "8")
    before = dict(os.environ)
    with pytest.raises(TimeoutError):
        with network_policy(2):
            assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "2"
            assert os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] == "0"
            assert os.environ["MLFLOW_ARTIFACT_UPLOAD_DOWNLOAD_TIMEOUT"] == "2"
            raise TimeoutError("offline")
    assert dict(os.environ) == before


def test_client_construction_is_also_bounded(monkeypatch):
    def construct(**kwargs):
        assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "3"
        assert os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] == "0"
        return "client"

    monkeypatch.setattr(
        "nlp_project.tracking.import_module",
        lambda name: SimpleNamespace(MlflowClient=construct),
    )
    assert (
        create_tracking_client(
            TrackingConfig(
                enabled=True, tracking_uri="http://localhost:5050", timeout_seconds=3
            )
        )
        == "client"
    )


@pytest.mark.parametrize("timeout", [0, -1, True, 1.5, 301])
def test_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="timeout"):
        TrackingConfig(timeout_seconds=timeout)


def test_client_connection_failure_does_not_stop_local_inference(
    tmp_path, model_config, inputs, monkeypatch
):
    monkeypatch.setattr(
        "nlp_project.models.runner.create_tracking_client",
        Mock(side_effect=TimeoutError("offline")),
    )
    result = run_inference(
        inputs=inputs,
        adapters=pair(model_config, inputs),
        output_dir=tmp_path / "local",
        generation=model_config.generation,
        runtime=model_config.runtime,
        tracking=TrackingConfig(enabled=True, tracking_uri="http://localhost:5050"),
    )
    assert result.status == "complete"
    meta = json.loads(result.metadata_path.read_text())
    assert meta["result_count"] == 4
    assert meta["tracking"]["status"] == "error"
    assert meta["tracking"]["errors"][0]["operation"] == "create_client"


def test_legacy_saved_ids_are_reused_without_uuid_tags(saved, remote):
    client, runs, _ = remote
    upload(saved)
    meta = json.loads((saved / "metadata.json").read_text())
    meta["tracking"].pop("execution_id")
    meta["tracking"].pop("timeout_seconds")
    meta["tracking"]["status"] = "error"
    (saved / "metadata.json").write_text(json.dumps(meta))
    for run in runs.values():
        run.data.tags.pop("tracking_execution_id")
        run.data.tags.pop("tracking_role")
    client.create_run.reset_mock()
    assert upload(saved)["status"] == "uploaded"
    client.create_run.assert_not_called()


def test_retry_does_not_rerun_failed_or_missing_model_outputs(saved, remote):
    meta = json.loads((saved / "metadata.json").read_text())
    meta["status"] = "complete_with_errors"
    meta["models"][0]["status"] = "complete_with_errors"
    (saved / "metadata.json").write_text(json.dumps(meta))
    assert upload(saved)["status"] == "uploaded"
    statuses = {
        call.args[0]: call.kwargs["status"]
        for call in remote[0].set_terminated.call_args_list
    }
    assert statuses == {"run-0": "FAILED", "run-1": "FAILED", "run-2": "FINISHED"}
    assert (
        json.loads((saved / "metadata.json").read_text())["status"]
        == "complete_with_errors"
    )
