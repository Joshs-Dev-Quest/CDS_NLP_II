"""Reevaluate existing MLflow runs without uploading inference artifacts."""

import fcntl
import hashlib
import json
from pathlib import Path
import shutil

from nlp_project.evaluation.metrics import evaluate_metrics, publish_metrics
from nlp_project.run_inputs import SOURCES, MANIFEST
from nlp_project.tracking import (
    create_tracking_client,
    network_policy,
    resolve_tracking_config,
)


def evaluate_run(
    *,
    run_id,
    tracking_uri,
    cache_dir,
    questions_csv=None,
    variants_csv=None,
    log_mlflow=True,
    statistics_enabled=None,
    statistics_seed=None,
):
    config = resolve_tracking_config(enabled=True, tracking_uri=tracking_uri)
    try:
        client = create_tracking_client(config)
        with network_policy(config.timeout_seconds):
            selected = client.get_run(run_id)
            parent_id = selected.data.tags.get("mlflow.parentRunId", run_id)
            parent = selected if parent_id == run_id else client.get_run(parent_id)
    except Exception as error:
        raise ValueError(f"Cannot load MLflow run {run_id}: {error}") from error
    key = hashlib.sha256(f"{config.tracking_uri}\0{parent_id}".encode()).hexdigest()
    directory = Path(cache_dir).expanduser().resolve() / key
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".evaluation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another evaluation is using this cached run") from error

        def download(name):
            destination = directory / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            downloaded = Path(
                client.download_artifacts(parent_id, name, str(destination.parent))
            )
            if downloaded.resolve() != destination.resolve():
                shutil.copyfile(downloaded, destination)

        try:
            with network_policy(config.timeout_seconds):
                download("metadata.json")
                metadata = json.loads(
                    (directory / "metadata.json").read_text(encoding="utf-8")
                )
                tracking = metadata["tracking"]
                if tracking["parent_run_id"] != parent_id:
                    raise ValueError(
                        "Downloaded metadata does not identify the selected parent run"
                    )
                # Verify every destination before writing evaluation metrics.
                for model in metadata["models"]:
                    child = client.get_run(tracking["child_run_ids"][model["model_id"]])
                    if (
                        child.info.experiment_id != parent.info.experiment_id
                        or child.data.tags.get("mlflow.parentRunId") != parent_id
                        or child.data.params.get("model_id") != model["model_id"]
                    ):
                        raise ValueError(
                            "Saved model run IDs do not match the selected MLflow run"
                        )
                files = ("configuration.json", "results.jsonl")
                if "evaluation_inputs" in metadata:
                    files += (*SOURCES, MANIFEST)
                for name in files:
                    download(name)
        except Exception as error:
            raise ValueError(
                f"Cannot download evaluation inputs for MLflow run {parent_id}: {error}"
            ) from error
        result = evaluate_metrics(
            run_dir=directory,
            questions_csv=questions_csv,
            variants_csv=variants_csv,
            log_mlflow=False,
            statistics_enabled=statistics_enabled,
            statistics_seed=statistics_seed,
        )
        if log_mlflow:
            # This publisher never calls upload_results or creates base runs.
            result["tracking"] = publish_metrics(
                directory, result, tracking_uri=config.tracking_uri
            )
        return result
