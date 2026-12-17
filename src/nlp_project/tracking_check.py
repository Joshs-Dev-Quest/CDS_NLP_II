"""Check remote tracking and artifact access without running inference."""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

from nlp_project.tracking import (
    create_tracking_client,
    network_policy,
    resolve_tracking_config,
)
from nlp_project.workflow_cli import (
    add_workflow_argument,
    selected_config,
    tracking_uri,
    defaults,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_workflow_argument(parser)
    parser.add_argument(
        "--job", action="store_true", help="Use the job tracking endpoint"
    )
    parser.add_argument("--tracking-uri", help="Overrides MLFLOW_TRACKING_URI")
    parser.add_argument("--experiment-name", default="map-vqa-connectivity")
    parser.add_argument("--tracking-timeout", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        config = resolve_tracking_config(
            enabled=True,
            tracking_uri=tracking_uri(
                args.tracking_uri,
                selected_config(args, project_default=args.job)
                or (defaults() if args.job else None),
                job=args.job,
            ),
            experiment_name=args.experiment_name,
            timeout_seconds=args.tracking_timeout,
        )
        with redirect_stdout(sys.stderr):
            client = create_tracking_client(config)
    except ValueError as error:
        parser.error(str(error))
    except Exception as error:
        print(f"MLflow client connection failed: {error}", file=sys.stderr)
        return 1
    host = socket.gethostname()
    job_id = os.environ.get("SLURM_JOB_ID")
    run_id = None
    try:
        with network_policy(config.timeout_seconds), redirect_stdout(sys.stderr):
            experiment = client.get_experiment_by_name(config.experiment_name)
            experiment_id = (
                experiment.experiment_id
                if experiment is not None
                else client.create_experiment(config.experiment_name)
            )
            run = client.create_run(
                experiment_id,
                tags={
                    "mlflow.runName": f"connectivity-{job_id or host}",
                    "run_kind": "connectivity-check",
                    "hostname": host,
                    "slurm_job_id": job_id or "not-in-slurm",
                },
            )
            run_id = run.info.run_id
            client.log_metric(run_id, "connectivity_ok", 1.0, synchronous=True)
            with TemporaryDirectory() as directory:
                artifact = Path(directory) / "connectivity.txt"
                contents = (
                    f"MLflow connectivity verified from {host}; Slurm job: {job_id}\n"
                )
                artifact.write_text(contents, encoding="utf-8")
                client.log_artifact(run_id, str(artifact))
                downloads = Path(directory) / "download"
                downloads.mkdir()
                downloaded = client.download_artifacts(
                    run_id, artifact.name, str(downloads)
                )
                if Path(downloaded).read_text(encoding="utf-8") != contents:
                    raise ValueError("downloaded connectivity artifact differs")
            if client.get_run(run_id).data.metrics.get("connectivity_ok") != 1.0:
                raise ValueError("dummy metric could not be read back")
            client.set_terminated(run_id, status="FINISHED")
    except Exception as error:
        if run_id is not None:
            try:
                with (
                    network_policy(config.timeout_seconds),
                    redirect_stdout(sys.stderr),
                ):
                    client.set_terminated(run_id, status="FAILED")
            except Exception:
                pass  # Connection loss can also prevent finalizing the dummy run.
        print(
            f"MLflow connectivity failed on {host} (run {run_id}): {error}",
            file=sys.stderr,
        )
        return 1
    print(
        json.dumps(
            {
                "status": "complete",
                "hostname": host,
                "slurm_job_id": job_id,
                "tracking_uri": config.tracking_uri,
                "run_id": run_id,
                "experiment_name": config.experiment_name,
                "artifact": "connectivity.txt",
            },
            indent=2,
        )
    )
    return 0
