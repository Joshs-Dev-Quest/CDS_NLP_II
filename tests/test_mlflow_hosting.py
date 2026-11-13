"""Hosting preflight and SSH forwarding do not require model or Scratch access."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from nlp_project.mlflow_hosting import (
    check_server_paths,
    server_settings,
    start_server,
    tunnel_command,
)
from nlp_project.workflow_commands import main
from nlp_project.workflow_config import load_workflow_config


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def workflow(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("""
[paths]
scratch = "unavailable-scratch"
[mlflow]
database = "state/tracking.db"
artifacts = "shared/artifacts"
log_file = "logs/mlflow.log"
port = 5100
tracking_uri = "http://127.0.0.1:5050"
job_tracking_uri = "http://compute-route.example:5100"
[ssh]
server = "login.example"
user = "reviewer"
local_port = 5050
""")
    return load_workflow_config(path)


def test_server_options_use_config_and_explicit_paths(workflow, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_PORT", "5300")
    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(
        port=5400,
        host="0.0.0.0",
        database=Path("other/db.sqlite"),
        artifacts=Path("files"),
        log_file=Path("other/server.log"),
    )
    result = server_settings(workflow, args)
    assert result.port == 5400
    assert result.host == "0.0.0.0"
    assert result.database == tmp_path / "other/db.sqlite"
    assert result.artifacts == tmp_path / "files"
    assert result.log_file == tmp_path / "other/server.log"
    check_server_paths(result)
    assert not (tmp_path / "other").exists()


def test_server_check_does_not_inspect_scratch_or_dataset(workflow, capsys):
    assert (
        main(
            [
                "config-check",
                "--workflow-config",
                str(workflow.source),
                "--use",
                "server",
            ]
        )
        == 0
    )
    assert "Configuration OK (server)" in capsys.readouterr().out
    assert not workflow.paths.scratch.exists()
    assert not workflow.mlflow.database.parent.exists()
    assert not workflow.mlflow.artifacts.exists()
    assert not workflow.mlflow.log_file.parent.exists()


@pytest.mark.parametrize("field", ["database", "artifacts", "log_file"])
def test_unwritable_parent_reports_setting_and_path_before_server_start(
    workflow, monkeypatch, field, capsys
):
    denied = getattr(workflow.mlflow, field)
    process = Mock()
    monkeypatch.setattr("nlp_project.mlflow_hosting.subprocess.Popen", process)
    # Check each setting independently by simulating denial only for its path.
    from nlp_project.workflow_cli import writable_destination

    target = denied if field == "artifacts" else denied.parent

    def check(path):
        if path == target:
            raise ValueError(f"Destination is not writable: {path}")
        writable_destination(path)

    monkeypatch.setattr("nlp_project.mlflow_hosting.writable_destination", check)
    with pytest.raises(SystemExit) as error:
        main(["mlflow", "--workflow-config", str(workflow.source)])
    assert error.value.code == 2
    assert f"mlflow.{field}" in capsys.readouterr().err
    process.assert_not_called()
    assert not workflow.mlflow.database.parent.exists()


@pytest.mark.parametrize("field", ["database", "log_file", "artifacts"])
def test_existing_readonly_storage_is_rejected(workflow, field):
    if os.geteuid() == 0:
        pytest.skip("root can write read-only storage")
    path = getattr(workflow.mlflow, field)
    path.parent.mkdir(parents=True)
    if field == "artifacts":
        path.mkdir()
        path.chmod(0o500)
    else:
        path.touch()
        path.chmod(0o400)
    try:
        with pytest.raises(ValueError, match=f"mlflow.{field}"):
            check_server_paths(workflow.mlflow)
    finally:
        path.chmod(0o700 if field == "artifacts" else 0o600)


def test_database_and_log_cannot_be_the_same_file(workflow):
    with pytest.raises(ValueError, match="different files"):
        check_server_paths(replace(workflow.mlflow, log_file=workflow.mlflow.database))


def test_creation_permission_error_names_the_setting(workflow, monkeypatch):
    monkeypatch.setattr(
        "nlp_project.mlflow_hosting.check_server_paths", lambda config: None
    )
    monkeypatch.setattr(
        Path, "mkdir", Mock(side_effect=PermissionError("permission denied"))
    )
    with pytest.raises(ValueError, match="Cannot prepare mlflow.database"):
        start_server(workflow.mlflow)


def test_tunnel_uses_ssh_settings_and_never_checks_server_storage(
    workflow, monkeypatch, capsys
):
    run = Mock(return_value=argparse.Namespace(returncode=0))
    monkeypatch.setattr("nlp_project.mlflow_hosting.subprocess.run", run)
    assert main(["mlflow-tunnel", "--workflow-config", str(workflow.source)]) == 0
    command = run.call_args.args[0]
    assert command == [
        "ssh",
        "-N",
        "-T",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        "-L",
        "127.0.0.1:5050:127.0.0.1:5100",
        "-l",
        "reviewer",
        "login.example",
    ]
    assert "http://127.0.0.1:5050" in capsys.readouterr().out
    assert not workflow.paths.scratch.exists()
    assert not workflow.mlflow.database.parent.exists()


def test_tunnel_explicit_ports_and_ipv6_target(workflow):
    args = argparse.Namespace(local_port=15050, remote_port=5500, remote_host="::1")
    command = tunnel_command(workflow, args)
    assert command[command.index("-L") + 1] == "127.0.0.1:15050:[::1]:5500"
    no_user = replace(workflow, ssh=replace(workflow.ssh, user=None))
    assert "-l" not in tunnel_command(no_user, args)
    with pytest.raises(ValueError, match="ssh.local_port"):
        tunnel_command(workflow, argparse.Namespace(local_port=0))


def test_missing_ssh_and_forward_failure_are_visible(workflow, monkeypatch, capsys):
    run = Mock(side_effect=FileNotFoundError("ssh"))
    monkeypatch.setattr("nlp_project.mlflow_hosting.subprocess.run", run)
    args = ["mlflow-tunnel", "--workflow-config", str(workflow.source)]
    with pytest.raises(SystemExit):
        main(args)
    assert "SSH client not found" in capsys.readouterr().err
    run.side_effect = None
    run.return_value = argparse.Namespace(returncode=255)
    assert main(args) == 255


def test_make_tunnel_from_other_directory_with_stub_ssh(workflow, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "ssh"
    executable.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    executable.chmod(0o755)
    result = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "-f",
            str(ROOT / "Makefile"),
            "mlflow-tunnel",
            f"CONFIG={workflow.source}",
            f"PYTHON_CMD={sys.executable}",
        ],
        cwd=tmp_path,
        env=dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}"),
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    command = json.loads(result.stdout.splitlines()[-1])
    assert "ExitOnForwardFailure=yes" in command
    assert "127.0.0.1:5050:127.0.0.1:5100" in command
