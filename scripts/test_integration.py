#!/usr/bin/env python3
"""Check Compose and MLflow persistence using isolated, disposable resources.

Run from the repository root: python3 scripts/test_integration.py
Requires Python 3.12+ and a running Docker daemon with Docker Compose.
No host Python packages, local .env, or model downloads are required.
Builds both images, tests tracking and persistence, and removes test containers,
volumes, networks and project-specific image tags, including on failure or Ctrl+C.
Docker's shared build/download caches are retained.
"""

import argparse
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
CLIENT_CHECK = ROOT / "tests/integration/mlflow_roundtrip.py"


class Compose:
    def __init__(self, project: str, env_file: Path) -> None:
        self.command = [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "--file",
            str(ROOT / "compose.yaml"),
            "--project-name",
            project,
        ]
        # Keep the selected Docker context, but isolate Compose settings and secrets.
        self.env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("COMPOSE_")
            and key
            not in {"POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD", "MLFLOW_PORT"}
        }

    def run(self, *args: str, code: str | None = None, timeout: int = 240) -> str:
        result = subprocess.run(
            [*self.command, *args],
            cwd=ROOT,
            env=self.env,
            input=code,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        if result.returncode:
            raise RuntimeError(
                f"docker compose {' '.join(args)} failed:\n{result.stdout}\n{result.stderr}"
            )
        return result.stdout.strip()

    def client_check(self, run_id: str | None = None) -> str:
        args = [
            "run",
            "--rm",
            "--no-deps",
            "-T",
            "--entrypoint",
            "python",
            "mlflow",
            "-",
        ]
        if run_id is not None:
            args.extend(["--run-id", run_id])
        output = self.run(*args, code=CLIENT_CHECK.read_text())
        return json.loads(output.splitlines()[-1])["run_id"]


def passed(message: str) -> None:
    print(f"PASS: {message}", flush=True)


def infrastructure_check(compose: Compose) -> set[str]:
    rows = [
        json.loads(line) for line in compose.run("ps", "--format", "json").splitlines()
    ]
    assert {row["Service"] for row in rows} == {"postgres", "mlflow"}, (
        "App started automatically"
    )
    for row in rows:
        assert row["Health"] == "healthy", f"{row['Service']} is not healthy"
        published = [
            port for port in (row.get("Publishers") or []) if port.get("PublishedPort")
        ]
        if row["Service"] == "postgres":
            assert not published, "PostgreSQL has a published host port"
        else:
            assert len(published) == 1 and published[0]["URL"] == "127.0.0.1", (
                "MLflow is not loopback-only"
            )
    return set(compose.run("ps", "--quiet", "postgres", "mlflow").splitlines())


def check(compose: Compose) -> None:
    compose.run("config", "--quiet")
    passed("Compose configuration valid")
    print("Building app and MLflow images...", flush=True)
    compose.run("build", "app", "mlflow", timeout=900)
    passed("Both images built")

    compose.run("up", "-d", "--no-build", "--wait", "--wait-timeout", "180")
    old_ids = infrastructure_check(compose)
    passed("Services healthy; app is on demand; ports restricted")
    output = compose.run("run", "--rm", "--no-deps", "-T", "app")
    assert "NLP project is ready" in output, "Unexpected application output"
    compose.run(
        "run",
        "--rm",
        "--no-deps",
        "-T",
        "app",
        "python",
        "-c",
        "import os; from urllib.request import urlopen; "
        "assert os.getuid() == 10001; "
        "assert urlopen(os.environ['MLFLOW_TRACKING_URI'] + '/health', timeout=5).status == 200",
    )
    passed("App runs without root and reaches MLflow")

    run_id = compose.client_check()
    passed(f"Run {run_id}: parameter, metric and artifact roundtrip verified")
    print("Removing and recreating containers; keeping volumes...", flush=True)
    compose.run("down")
    compose.run("up", "-d", "--no-build", "--wait", "--wait-timeout", "180")
    new_ids = infrastructure_check(compose)
    assert len(old_ids) == len(new_ids) == 2 and old_ids.isdisjoint(new_ids), (
        "Containers were not recreated"
    )
    assert compose.client_check(run_id) == run_id, "Run ID changed"
    passed("Same run, parameter, metric and artifact survive container recreation")


def interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    if sys.flags.optimize:
        print(
            "Run without -O: assertions are required for these checks.", file=sys.stderr
        )
        return 1
    signal.signal(signal.SIGTERM, interrupt)
    project = "nlp-integration-" + secrets.token_hex(6)
    print(f"Isolated test project: {project}", flush=True)
    exit_code = 0
    with TemporaryDirectory(prefix="nlp-integration-") as directory:
        env_file = Path(directory) / ".env"
        env_file.write_text(
            "POSTGRES_DB=mlflow\nPOSTGRES_USER=mlflow\n"
            f"POSTGRES_PASSWORD={secrets.token_urlsafe(32)}\n"
            # Docker assigns an available host port, avoiding local port conflicts.
            "MLFLOW_PORT=0\n"
        )
        env_file.chmod(0o600)
        compose = Compose(project, env_file)
        try:
            check(compose)
        except KeyboardInterrupt:
            print("Interrupted; cleaning up test resources.", file=sys.stderr)
            exit_code = 130
        except (
            AssertionError,
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            subprocess.TimeoutExpired,
        ) as error:
            print(f"FAIL: {error}", file=sys.stderr)
            exit_code = 1
            try:
                print(
                    compose.run("logs", "--no-color", "--tail", "60", timeout=30),
                    file=sys.stderr,
                )
            except (OSError, RuntimeError, subprocess.TimeoutExpired):
                pass
        finally:
            try:
                compose.run(
                    "--profile",
                    "jobs",
                    "down",
                    "--volumes",
                    "--rmi",
                    "local",
                    "--remove-orphans",
                )
                passed("Test containers, volumes, network and image tags removed")
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                print(f"Cleanup failed for project {project}: {error}", file=sys.stderr)
                exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
