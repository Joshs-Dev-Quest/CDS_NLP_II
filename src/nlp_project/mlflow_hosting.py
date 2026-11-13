"""Foreground MLflow hosting and SSH forwarding using shared configuration."""

from contextlib import contextmanager
from dataclasses import replace
import os
import signal
import subprocess
import sys
from threading import current_thread, main_thread
from urllib.parse import urlsplit

from nlp_project.workflow_cli import choose, path_setting, writable_destination
from nlp_project.workflow_config import _host, _port


def server_settings(workflow, args):
    port = choose(getattr(args, "port", None), ("MLFLOW_PORT",), workflow.mlflow.port)
    try:
        port = int(port) if isinstance(port, str) else port
    except ValueError as error:
        raise ValueError("MLFLOW_PORT must be an integer from 1 to 65535") from error
    config = workflow.mlflow
    return replace(
        config,
        host=_host(choose(getattr(args, "host", None), (), config.host), "mlflow.host"),
        port=_port(port, "mlflow.port / MLFLOW_PORT"),
        **{
            name: path_setting(getattr(args, name, None), (), getattr(config, name))
            for name in ("database", "artifacts", "log_file")
        },
    )


def check_server_paths(config):
    """Inspect only server storage, without creating or modifying anything."""
    if config.database == config.log_file:
        raise ValueError("mlflow.database and mlflow.log_file must be different files")
    for name in ("database", "log_file", "artifacts"):
        path = getattr(config, name)
        try:
            if name == "artifacts":
                writable_destination(path)
            else:
                writable_destination(path.parent)
                if path.exists() and (
                    not path.is_file()
                    or not os.access(
                        path, os.W_OK | (os.R_OK if name == "database" else 0)
                    )
                ):
                    raise ValueError(f"File is not writable: {path}")
        except (OSError, ValueError) as error:
            raise ValueError(f"mlflow.{name}: {error}") from error


def server_command(config):
    # Include the job's configured Host header when MLflow is reached directly
    # from compute nodes; browser forwarding still uses localhost.
    job_host = urlsplit(config.job_tracking_uri).hostname
    job_host = f"[{job_host}]" if ":" in job_host else job_host
    hosts = [
        "localhost",
        "localhost:*",
        "127.0.0.1",
        "127.0.0.1:*",
        "[::1]",
        "[::1]:*",
        job_host,
        f"{job_host}:*",
    ]
    return [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--host",
        config.host,
        "--port",
        str(config.port),
        "--workers",
        "1",
        "--backend-store-uri",
        f"sqlite:///{config.database}",
        "--serve-artifacts",
        "--artifacts-destination",
        str(config.artifacts),
        "--default-artifact-root",
        "mlflow-artifacts:/",
        "--allowed-hosts",
        ",".join(dict.fromkeys(hosts)),
    ]


@contextmanager
def _termination_interrupt():
    previous = None
    if current_thread() is main_thread():
        previous = signal.getsignal(signal.SIGTERM)

        def interrupt(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def _stop_server(process):
    # MLflow starts its own worker process: terminate the entire child group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def start_server(config):
    check_server_paths(config)
    for name in ("database", "log_file", "artifacts"):
        path = getattr(config, name)
        try:
            (path if name == "artifacts" else path.parent).mkdir(
                parents=True, exist_ok=True
            )
        except OSError as error:
            raise ValueError(
                f"Cannot prepare mlflow.{name} at {path}: {error}"
            ) from error
    try:
        log = config.log_file.open("a", encoding="utf-8", buffering=1)
    except OSError as error:
        raise ValueError(
            f"Cannot write mlflow.log_file at {config.log_file}: {error}"
        ) from error
    print(
        f"MLflow database: {config.database}\nArtifacts: {config.artifacts}\nLog: {config.log_file}",
        flush=True,
    )
    with log, _termination_interrupt():
        process = subprocess.Popen(
            server_command(config),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )
        try:
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
            status = process.wait()
            if status:
                print(
                    f"MLflow exited with status {status}; see {config.log_file}",
                    file=sys.stderr,
                )
            return status
        except KeyboardInterrupt:
            return 130
        finally:
            _stop_server(process)
            process.stdout.close()


def tunnel_command(workflow, args):
    ssh = workflow.ssh
    local_port = _port(
        choose(getattr(args, "local_port", None), (), ssh.local_port), "ssh.local_port"
    )
    remote_port = _port(
        choose(getattr(args, "remote_port", None), (), workflow.mlflow.port),
        "SSH remote port",
    )
    remote_host = _host(
        choose(getattr(args, "remote_host", None), (), ssh.remote_host),
        "ssh.remote_host",
    )
    if ":" in remote_host:
        remote_host = f"[{remote_host}]"
    forward = f"127.0.0.1:{local_port}:{remote_host}:{remote_port}"
    # -l avoids interpreting any username as part of an option/host expression.
    return [
        "ssh",
        "-N",
        "-T",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        "-L",
        forward,
        *(["-l", ssh.user] if ssh.user else []),
        ssh.server,
    ]


def start_tunnel(workflow, args):
    command = tunnel_command(workflow, args)
    local_port = getattr(args, "local_port", None) or workflow.ssh.local_port
    print(
        f"Opening SSH tunnel. After authentication, open http://127.0.0.1:{local_port}.\nLeave this terminal open; Ctrl+C closes the tunnel.",
        flush=True,
    )
    try:
        return subprocess.run(command, check=False).returncode
    except FileNotFoundError as error:
        raise ValueError(
            "SSH client not found; install OpenSSH or add ssh to PATH"
        ) from error
    except KeyboardInterrupt:
        return 130
