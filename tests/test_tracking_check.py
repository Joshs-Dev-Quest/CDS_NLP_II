"""Connectivity checks use mocked HTTP clients in ordinary tests."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nlp_project.tracking_check import main


@pytest.fixture
def client(monkeypatch):
    client = Mock()
    client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="exp")
    client.create_run.return_value = SimpleNamespace(
        info=SimpleNamespace(run_id="check-run")
    )
    client.get_run.return_value = SimpleNamespace(
        data=SimpleNamespace(metrics={"connectivity_ok": 1.0})
    )
    contents = []
    client.log_artifact.side_effect = lambda run, path: contents.append(
        Path(path).read_bytes()
    )

    def download(run, name, directory):
        path = Path(directory) / name
        path.write_bytes(contents[0])
        return str(path)

    client.download_artifacts.side_effect = download
    monkeypatch.setattr(
        "nlp_project.tracking_check.create_tracking_client", lambda config: client
    )
    return client


def test_check_logs_metric_and_artifact_and_reports_compute_host(
    client, monkeypatch, capsys
):
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:15000")
    monkeypatch.setattr(
        "nlp_project.tracking_check.socket.gethostname", lambda: "compute-1"
    )
    assert main([]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["hostname"] == "compute-1"
    assert result["slurm_job_id"] == "42"
    assert result["run_id"] == "check-run"
    client.log_metric.assert_called_once_with(
        "check-run", "connectivity_ok", 1.0, synchronous=True
    )
    client.set_terminated.assert_called_once_with("check-run", status="FINISHED")
    assert (
        client.create_run.call_args.kwargs["tags"]["run_kind"] == "connectivity-check"
    )


@pytest.mark.parametrize(
    "operation",
    ["get_experiment_by_name", "log_metric", "log_artifact", "download_artifacts"],
)
def test_connection_errors_are_reported_with_nonzero_exit(client, capsys, operation):
    getattr(client, operation).side_effect = TimeoutError("tunnel unavailable")
    assert main(["--tracking-uri", "http://localhost:15000"]) == 1
    assert "tunnel unavailable" in capsys.readouterr().err
    if operation != "get_experiment_by_name":
        client.set_terminated.assert_called_once_with("check-run", status="FAILED")


def test_check_fails_if_artifact_does_not_roundtrip(client, tmp_path):
    path = tmp_path / "wrong.txt"
    path.write_text("wrong")
    client.download_artifacts.side_effect = None
    client.download_artifacts.return_value = str(path)
    assert main(["--tracking-uri", "http://localhost:15000"]) == 1
    client.set_terminated.assert_called_once_with("check-run", status="FAILED")


def test_invalid_configuration_does_not_create_run(client):
    with pytest.raises(SystemExit) as error:
        main(["--tracking-uri", "sqlite:///mlflow.db"])
    assert error.value.code == 2
    client.create_run.assert_not_called()
