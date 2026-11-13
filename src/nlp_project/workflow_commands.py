"""Make/Slurm entry points for configuration and experiment submission."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from nlp_project.workflow_cli import (
    PROJECT_ROOT,
    add_workflow_argument,
    selected_config,
    check_config,
    choose,
    defaults,
)
from nlp_project.workflow_config import _port


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser(
        "config-init", help="Copy the template without overwriting an existing file"
    )
    add_workflow_argument(init)
    check = sub.add_parser(
        "config-check",
        help="Validate configuration and optionally operation-specific paths",
    )
    add_workflow_argument(check)
    check.add_argument(
        "--use",
        choices=("syntax", "convert", "experiment", "evaluation"),
        default="syntax",
    )
    check.add_argument("--run-dir", type=Path)
    submit = sub.add_parser(
        "submit", help="Submit an experiment with an absolute configuration path"
    )
    add_workflow_argument(submit)
    server = sub.add_parser("mlflow", help="Start the tracking server")
    add_workflow_argument(server)
    server.add_argument("--port", type=int)
    sub.add_parser("experiment", help="Run an experiment inside a Slurm job")
    # The experiment CLI owns its arguments and validation.
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "experiment":
        from nlp_project.__main__ import main as experiment_main

        return experiment_main(raw[1:], batch=True)
    args, extra = parser.parse_known_args(raw)
    if extra and args.command != "submit":
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    try:
        if args.command == "config-init":
            destination = (
                Path(
                    choose(
                        args.workflow_config, ("CONFIG",), PROJECT_ROOT / "config.toml"
                    )
                )
                .expanduser()
                .absolute()
            )
            # Exclusive creation also protects against concurrent initialization.
            contents = (PROJECT_ROOT / "config.example.toml").read_bytes()
            with destination.open("xb") as stream:
                stream.write(contents)
            print(
                f"Created {destination}. Adjust paths and endpoints before running experiments."
            )
            return 0
        workflow = selected_config(args, project_default=args.command == "mlflow")
        if workflow is None and args.command == "mlflow":
            workflow = defaults()
        if workflow is None:
            parser.error(
                "Select --workflow-config or CONFIG (first run: make config-init)"
            )
        if args.command == "config-check":
            check_config(workflow, args.use, args.run_dir)
            print(f"Configuration OK ({args.use}): {workflow.source}")
            return 0
        if args.command == "submit":
            environment = dict(
                os.environ,
                WORKFLOW_PROJECT_ROOT=str(PROJECT_ROOT),
                CONFIG=str(workflow.source),
            )
            return subprocess.run(
                [
                    "sbatch",
                    f"--chdir={Path.cwd()}",
                    "--export=ALL",
                    str(PROJECT_ROOT / "scripts/run_experiment.sh"),
                    "--workflow-config",
                    str(workflow.source),
                    *extra,
                ],
                cwd=Path.cwd(),
                env=environment,
                check=False,
            ).returncode
        # Storage stays in the checkout until the hosting step. Central port
        # selection is wired now so shell scripts no longer own a port default.
        port = choose(args.port, ("MLFLOW_PORT",), workflow.mlflow.port)
        try:
            port = int(port) if isinstance(port, str) else port
        except ValueError as error:
            raise ValueError(
                "MLFLOW_PORT must be an integer from 1 to 65535"
            ) from error
        _port(port, "MLFLOW_PORT")
        storage = PROJECT_ROOT / ".mlflow"
        (storage / "artifacts").mkdir(parents=True, exist_ok=True)
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "mlflow",
                "server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--backend-store-uri",
                f"sqlite:///{storage}/mlflow.db",
                "--serve-artifacts",
                "--artifacts-destination",
                str(storage / "artifacts"),
                "--default-artifact-root",
                "mlflow-artifacts:/",
            ],
            check=False,
        ).returncode
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
