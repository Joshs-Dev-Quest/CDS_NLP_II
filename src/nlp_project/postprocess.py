"""Evaluate saved outputs, then publish them; retry without importing adapters."""

from copy import deepcopy
from datetime import UTC, datetime
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from nlp_project.evaluation.metrics import evaluate_metrics, publish_metrics
from nlp_project.tracking import (
    create_tracking_client,
    network_policy,
    resolve_tracking_config,
)
from nlp_project.upload import _read_results, upload_results
from nlp_project.workflow_state import load_workflow, overall_status, save_workflow


def _error(error):
    return {"type": type(error).__name__, "message": str(error)}


def _publish_status(directory, state, tracking_uri):
    metadata = _read_results(directory)
    tracking = metadata["tracking"]
    config = resolve_tracking_config(
        enabled=True,
        tracking_uri=tracking_uri or tracking["tracking_uri"],
        timeout_seconds=tracking.get("timeout_seconds", 5),
    )
    client = create_tracking_client(config)
    # Keep the local status conservative until every remote operation is acknowledged.
    candidate = deepcopy(state)
    candidate["upload"] = {"enabled": True, "status": "complete"}
    candidate["status"] = overall_status(candidate)
    with (
        network_policy(config.timeout_seconds),
        TemporaryDirectory(prefix="workflow-status-") as folder,
    ):
        parent_id = tracking["parent_run_id"]
        report = Path(folder) / "workflow.json"
        try:
            for key, value in {
                "workflow_status": "running",
                "inference_status": candidate["inference"]["status"],
                "evaluation_status": candidate["evaluation"]["status"],
                "upload_status": "running",
            }.items():
                client.set_tag(parent_id, key, value, synchronous=True)
            report.write_text(
                json.dumps(candidate, indent=2, ensure_ascii=False, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            client.log_artifact(parent_id, str(report))
            client.set_tag(parent_id, "upload_status", "complete", synchronous=True)
            client.set_tag(
                parent_id, "workflow_status", candidate["status"], synchronous=True
            )
            remote_status = (
                "FINISHED"
                if candidate["status"] == "complete"
                else "KILLED"
                if candidate["status"] == "interrupted"
                else "FAILED"
            )
            client.set_terminated(
                parent_id,
                status=remote_status,
                end_time=int(datetime.now(UTC).timestamp() * 1000),
            )
        except Exception as error:
            # A late failure must not leave a successful status when the server
            # is reachable. If disconnected, the local error remains authoritative.
            try:
                failed = deepcopy(state)
                failed["upload"] = {
                    "enabled": True,
                    "status": "error",
                    "error": _error(error),
                }
                failed["status"] = overall_status(failed)
                client.set_tag(
                    parent_id, "workflow_status", failed["status"], synchronous=True
                )
                client.set_tag(parent_id, "upload_status", "error", synchronous=True)
                client.set_terminated(parent_id, status="FAILED")
                report.write_text(
                    json.dumps(failed, indent=2, ensure_ascii=False, allow_nan=False)
                    + "\n",
                    encoding="utf-8",
                )
                client.log_artifact(parent_id, str(report))
            except Exception:
                pass
            raise
    return candidate


def complete_workflow(
    directory,
    *,
    tracking_uri=None,
    dry_run=False,
    experiment_name=None,
    run_name=None,
    timeout_seconds=None,
):
    """Retry evaluation/publication from finalized, checksummed local results.

    The saved evaluation switch applies even when the current config changes.
    An explicit tracking URI also permits publishing a previously local-only run.
    """
    directory = Path(directory).expanduser().resolve()
    state = load_workflow(directory)
    if dry_run:
        plan = (
            upload_results(
                directory,
                tracking_uri=tracking_uri,
                experiment_name=experiment_name,
                run_name=run_name,
                timeout_seconds=timeout_seconds,
                dry_run=True,
            )
            if state["upload"]["enabled"] or tracking_uri
            else None
        )
        if plan is None:
            _read_results(directory)
        return {
            "status": "validated",
            "output_dir": str(directory),
            "workflow": state,
            "publication": plan,
        }
    with (directory / ".workflow.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another process is completing this workflow") from error
        # Load after acquiring the lock; a concurrent process may have just finished.
        state = load_workflow(directory)
        metadata = _read_results(directory)
        state["inference"] = {"status": metadata["status"]}
        state["status"] = "running"
        if tracking_uri is not None:
            state["upload"]["enabled"] = True
        state["upload"] = {
            "enabled": state["upload"]["enabled"],
            "status": "pending" if state["upload"]["enabled"] else "disabled",
        }
        save_workflow(directory, state)
        evaluation = None
        if state["evaluation"]["enabled"]:
            state["evaluation"] = {"enabled": True, "status": "running"}
            save_workflow(directory, state)
            try:
                evaluation = evaluate_metrics(run_dir=directory, log_mlflow=False)
                state["evaluation"] = {
                    "enabled": True,
                    "status": "complete",
                    "output_dir": str(
                        Path(evaluation["output_dir"]).relative_to(directory)
                    ),
                }
            except Exception as error:
                state["evaluation"] = {
                    "enabled": True,
                    "status": "error",
                    "error": _error(error),
                }
            except (KeyboardInterrupt, SystemExit):
                state["evaluation"]["status"] = "interrupted"
                state["status"] = "interrupted"
                save_workflow(directory, state)
                raise
        else:
            state["evaluation"] = {"enabled": False, "status": "disabled"}
        save_workflow(directory, state)
        if state["upload"]["enabled"]:
            state["upload"]["status"] = "running"
            save_workflow(directory, state)
            try:
                uploaded = upload_results(
                    directory,
                    tracking_uri=tracking_uri,
                    experiment_name=experiment_name,
                    run_name=run_name,
                    timeout_seconds=timeout_seconds,
                )
                if uploaded["status"] == "error":
                    raise ValueError(
                        f"Inference upload failed: {uploaded.get('errors', [])}"
                    )
                if evaluation is not None:
                    published = publish_metrics(
                        directory, evaluation, tracking_uri=tracking_uri
                    )
                    if published["status"] != "complete":
                        raise ValueError(f"Evaluation upload failed: {published}")
                state = _publish_status(directory, state, tracking_uri)
            except Exception as error:
                state["upload"] = {
                    "enabled": True,
                    "status": "error",
                    "error": _error(error),
                }
            except (KeyboardInterrupt, SystemExit):
                state["upload"]["status"] = "interrupted"
                state["status"] = "interrupted"
                save_workflow(directory, state)
                raise
        state["status"] = overall_status(state)
        save_workflow(directory, state)
        return {
            "status": state["status"],
            "output_dir": str(directory),
            **{name: state[name] for name in ("inference", "evaluation", "upload")},
        }
