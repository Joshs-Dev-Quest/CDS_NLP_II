"""Upload saved inference files without loading data or model adapters."""

from dataclasses import asdict
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
from nlp_project.run_inputs import validate_snapshot
from nlp_project.workflow_state import load_workflow

from nlp_project.tracking import (
    ExperimentTracker,
    create_tracking_client,
    resolve_tracking_config,
    artifact_digest,
)


def _read_results(directory):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_snapshot(directory, metadata)
    configuration = json.loads(
        (directory / "configuration.json").read_text(encoding="utf-8")
    )
    if configuration.get("experiment", {}).get("automatic_workflow") is True:
        try:
            load_workflow(directory)
        except (OSError, ValueError) as error:
            raise ValueError(
                "Managed workflow requires a valid workflow.json; restore the complete saved run directory before recovery"
            ) from error
    if metadata.get("schema_version") != 2:
        raise ValueError("upload requires metadata schema version 2")
    if metadata.get("status") not in {
        "complete",
        "complete_with_errors",
        "failed",
        "interrupted",
    }:
        raise ValueError("cannot upload a running or unfinalized experiment")
    required = {
        "input_sha256",
        "input_count",
        "prompt_version",
        "prompt_sha256",
        "generation",
        "runtime",
        "models",
        "run_id",
        "execution_mode",
        "git_revision",
        "git_dirty",
        "slurm_job_id",
        "tracking",
        "started_at",
        "finished_at",
    }
    if not required <= metadata.keys():
        raise ValueError("incomplete run metadata")
    for key in ("started_at", "finished_at"):
        datetime.fromisoformat(metadata[key])
    if not metadata["models"] or len(
        {m["model_id"] for m in metadata["models"]}
    ) != len(metadata["models"]):
        raise ValueError("invalid model manifest")
    for key in (
        "generation",
        "runtime",
        "execution_mode",
        "prompt_version",
        "prompt_instruction",
    ):
        if configuration.get(key) != metadata.get(key):
            raise ValueError(f"configuration snapshot differs from metadata: {key}")
    for model, settings in zip(
        metadata["models"], configuration["models"], strict=True
    ):
        if any(model.get(key) != value for key, value in settings.items()):
            raise ValueError("model configuration snapshot differs from metadata")
    counts = {model["model_id"]: 0 for model in metadata["models"]}
    with (directory / "results.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("model_id") not in counts:
                raise ValueError("result refers to an unknown model")
            counts[row["model_id"]] += 1
    if sum(counts.values()) != metadata.get("result_count") or any(
        counts[m["model_id"]] != m["result_count"] for m in metadata["models"]
    ):
        raise ValueError("saved result counts do not match metadata")
    return metadata


def upload_results(
    directory: str | Path,
    *,
    tracking_uri=None,
    experiment_name=None,
    run_name=None,
    timeout_seconds=None,
    dry_run=False,
) -> dict:
    """Reuse saved IDs and reconcile uncertain creations by execution tags.

    Concurrent uploads of this directory are rejected with an advisory lock.
    Inference files/configuration are never rewritten; only tracking metadata is.
    """
    directory = Path(directory)

    def prepare():
        metadata = _read_results(directory)
        state = metadata["tracking"]
        uri = tracking_uri
        if uri is None:
            uri = os.environ.get("MLFLOW_TRACKING_URI") or state.get("tracking_uri")
        name = (
            experiment_name if experiment_name is not None else state["experiment_name"]
        )
        if state["parent_run_id"] and name != state["experiment_name"]:
            raise ValueError(
                "cannot change experiment name when MLflow run IDs are saved"
            )
        config = resolve_tracking_config(
            enabled=True,
            tracking_uri=uri,
            experiment_name=name,
            run_name=run_name if run_name is not None else state.get("run_name"),
            timeout_seconds=timeout_seconds
            if timeout_seconds is not None
            else state.get("timeout_seconds", 5),
        )
        return metadata, config

    if dry_run:
        metadata, config = prepare()
        return {
            "status": "validated",
            "output_dir": str(directory),
            "tracking": asdict(config),
        }
    # Leave the inode in place: unlinking would allow competing independent locks.
    with (directory / ".upload.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another upload is using this result directory") from error
        metadata, config = prepare()
        state = metadata["tracking"]
        try:
            receipt = json.loads((directory / ".mlflow-upload.json").read_text())
        except (OSError, ValueError):
            receipt = {}
        if (
            state["status"] == "complete"
            and receipt.get("sha256") == artifact_digest(directory)
            and state.get("tracking_uri") == config.tracking_uri
            and state["experiment_name"] == config.experiment_name
            and state.get("run_name") == config.run_name
        ):
            return {
                "status": "already_uploaded",
                "parent_run_id": state["parent_run_id"],
            }
        client = create_tracking_client(config)
        state.update(asdict(config))
        state["status"] = "running"

        def save():
            temporary = directory / ".metadata.json.tmp"
            temporary.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, directory / "metadata.json")

        save()
        tracker = ExperimentTracker(client, metadata, save)
        try:
            tracker.start(recover=True)
            tracker.finish(directory)
        except (Exception, KeyboardInterrupt) as error:
            state["status"] = "error"
            state["errors"].append(
                {
                    "operation": "upload",
                    "type": type(error).__name__,
                    "message": str(error),
                }
            )
            save()
            raise
        return {
            "status": "uploaded" if state["status"] == "complete" else "error",
            "parent_run_id": state["parent_run_id"],
            "errors": state["errors"],
        }
