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
from nlp_project.mlflow_hosting import server_settings, start_server, start_tunnel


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
        choices=("syntax", "convert", "experiment", "evaluation", "server"),
        default="syntax",
    )
    check.add_argument("--run-dir", type=Path)
    check.add_argument("--questions-csv", type=Path)
    check.add_argument("--variants-csv", type=Path)
    submit = sub.add_parser(
        "submit", help="Submit an experiment with an absolute configuration path"
    )
    add_workflow_argument(submit)
    server = sub.add_parser("mlflow", help="Start the tracking server")
    add_workflow_argument(server)
    server.add_argument("--port", type=int)
    server.add_argument("--host")
    server.add_argument("--database", type=Path)
    server.add_argument("--artifacts", type=Path)
    server.add_argument("--log-file", type=Path)
    tunnel = sub.add_parser(
        "mlflow-tunnel",
        help="Forward a local port to the hosted MLflow server over SSH",
    )
    add_workflow_argument(tunnel)
    tunnel.add_argument("--local-port", type=int)
    tunnel.add_argument("--remote-port", type=int)
    tunnel.add_argument("--remote-host")
    resume = sub.add_parser(
        "resume", help="Retry saved evaluation and publication without inference"
    )
    add_workflow_argument(resume)
    resume.add_argument("--run-dir", required=True, type=Path)
    resume.add_argument("--tracking-uri")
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
                        args.workflow_config,
                        ("CONFIG",),
                        PROJECT_ROOT / "configs/workflow.toml",
                    )
                )
                .expanduser()
                .absolute()
            )
            # Exclusive creation also protects against concurrent initialization.
            contents = (PROJECT_ROOT / "configs/workflow.example.toml").read_bytes()
            with destination.open("xb") as stream:
                stream.write(contents)
            print(
                f"Created {destination}. Adjust paths and endpoints before running experiments."
            )
            return 0
        if args.command == "resume":
            from nlp_project.postprocess import complete_workflow
            from nlp_project.workflow_cli import tracking_uri

            workflow = selected_config(args)
            completed = complete_workflow(
                args.run_dir, tracking_uri=tracking_uri(args.tracking_uri, workflow)
            )
            import json

            print(json.dumps(completed, indent=2))
            return 0 if completed["status"] == "complete" else 1
        workflow = selected_config(args, project_default=args.command == "mlflow")
        if workflow is None and args.command == "mlflow":
            workflow = defaults()
        if workflow is None:
            parser.error(
                "Select --workflow-config or CONFIG (first run: make config-init)"
            )
        if args.command == "config-check":
            check_config(
                workflow, args.use, args.run_dir, args.questions_csv, args.variants_csv
            )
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
                    str(PROJECT_ROOT / "scripts/slurm/run_experiment.sh"),
                    "--workflow-config",
                    str(workflow.source),
                    *extra,
                ],
                cwd=Path.cwd(),
                env=environment,
                check=False,
            ).returncode
        if args.command == "mlflow-tunnel":
            return start_tunnel(workflow, args)
        return start_server(server_settings(workflow, args))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
