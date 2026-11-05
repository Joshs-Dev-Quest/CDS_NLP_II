"""Optional remote tracking settings and lazy MLflow client construction."""

from dataclasses import dataclass
from importlib import import_module
import json
import logging
import os
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True, kw_only=True)
class TrackingConfig:
    enabled: bool = False
    tracking_uri: str | None = None
    experiment_name: str = "map-vqa-robustness"
    run_name: str | None = None

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("tracking enabled must be a boolean")
        for name in ("experiment_name", "run_name"):
            value = getattr(self, name)
            if value is None and name == "run_name":
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.enabled and self.tracking_uri is None:
            raise ValueError("tracking requires --tracking-uri or MLFLOW_TRACKING_URI")
        if self.tracking_uri is not None:
            uri = self.tracking_uri
            if not isinstance(uri, str) or any(c.isspace() for c in uri):
                raise ValueError("tracking URI must be an HTTP(S) server URL")
            try:
                parsed = urlsplit(uri)
                valid = (
                    parsed.scheme in {"http", "https"}
                    and bool(parsed.hostname)
                    and not parsed.query
                    and not parsed.fragment
                    and (parsed.port is None or parsed.port > 0)
                )
            except ValueError:
                valid = False
            if not valid:
                raise ValueError("tracking URI must be an HTTP(S) server URL")


def resolve_tracking_config(
    *,
    enabled: bool = False,
    tracking_uri: str | None = None,
    experiment_name: str = "map-vqa-robustness",
    run_name: str | None = None,
) -> TrackingConfig:
    """Resolve CLI > environment; environment alone never enables tracking."""
    if enabled and tracking_uri is None:
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    return TrackingConfig(
        enabled=enabled,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        run_name=run_name,
    )


def create_tracking_client(config: TrackingConfig):
    """Return an explicitly configured MlflowClient, or None when disabled.

    This factory does not create experiments/runs or log data. Callers must not
    invoke it during dry-run validation. No global MLflow URI is modified.
    """
    if not config.enabled:
        return None
    try:
        tracking = import_module("mlflow.tracking")
    except ModuleNotFoundError as error:
        if error.name not in {"mlflow", "mlflow.tracking"}:
            raise
        raise ValueError(
            "MLflow client is not installed; run uv sync --locked --group tracking"
        ) from error
    return tracking.MlflowClient(tracking_uri=config.tracking_uri)


def mlflow_status(status: str) -> str:
    """Missing answers and partial failures are failed experiments."""
    if status == "complete":
        return "FINISHED"
    if status in {"interrupted", "pending"}:
        return "KILLED"
    return "FAILED"


class ExperimentTracker:
    """Mirror local run data to MLflow; preserve IDs after every creation.

    Stop remote calls after the first tracking error. Local inference continues;
    the manifest records the error independently of the inference status.
    """

    def __init__(self, client, metadata: dict, save):
        self.client = client
        self.metadata = metadata
        self.state = metadata["tracking"]
        self.save = save

    def _call(self, method, *args, **kwargs):
        if self.state["status"] == "error":
            return None
        try:
            return getattr(self.client, method)(*args, **kwargs)
        except Exception as error:
            self.state["status"] = "error"
            self.state["errors"].append(
                {
                    "operation": method,
                    "type": type(error).__name__,
                    "message": str(error),
                }
            )
            self.save()
            logging.getLogger(__name__).warning("MLflow %s failed: %s", method, error)
            return None

    def _params(self, run_id, values, prefix=""):
        for key, value in values.items():
            name = f"{prefix}{key}"
            if isinstance(value, dict):
                self._params(run_id, value, name + ".")
            elif value is not None:
                self._call(
                    "log_param",
                    run_id,
                    name,
                    json.dumps(value) if not isinstance(value, str) else value,
                    synchronous=True,
                )

    def start(self):
        state, meta = self.state, self.metadata
        experiment = self._call("get_experiment_by_name", state["experiment_name"])
        if state["status"] == "error":
            return
        experiment_id = (
            experiment.experiment_id
            if experiment is not None
            else self._call("create_experiment", state["experiment_name"])
        )
        if experiment_id is None:
            return
        state["experiment_id"] = experiment_id
        tags = {
            "execution_mode": meta["execution_mode"],
            "local_run_id": meta["run_id"],
        }
        for name in ("git_revision", "git_dirty", "slurm_job_id"):
            if meta[name] is not None:
                tags[name] = str(meta[name])
        parent = self._call(
            "create_run",
            experiment_id,
            tags={**tags, "mlflow.runName": state["run_name"] or meta["run_id"]},
        )
        if parent is None:
            return
        state["parent_run_id"] = parent.info.run_id
        self.save()
        common = {
            name: meta[name]
            for name in (
                "execution_mode",
                "input_sha256",
                "input_count",
                "prompt_version",
                "prompt_sha256",
                "generation",
                "runtime",
            )
        }
        self._params(parent.info.run_id, common)
        for model in meta["models"]:
            child = self._call(
                "create_run",
                experiment_id,
                tags={
                    **tags,
                    "mlflow.parentRunId": parent.info.run_id,
                    "mlflow.runName": model["model_id"],
                },
            )
            if child is None:
                break
            state["child_run_ids"][model["model_id"]] = child.info.run_id
            self.save()
            self._params(child.info.run_id, common)
            self._params(
                child.info.run_id,
                {
                    key: model[key]
                    for key in (
                        "model_id",
                        "revision",
                        "trust_remote_code",
                        "preprocessing",
                    )
                },
            )

    def _finish_run(self, run_id, record):
        self._call(
            "set_tag", run_id, "inference_status", record["status"], synchronous=True
        )
        for key in (
            "runtime_seconds",
            "load_seconds",
            "result_count",
            "missing_count",
            "error_count",
            "close_error_count",
            "token_limit_hits",
            "token_limit_observations",
        ):
            if record.get(key) is not None:
                self._call("log_metric", run_id, key, record[key], synchronous=True)
        self._call("set_terminated", run_id, status=mlflow_status(record["status"]))

    def finish(self, output_dir: Path):
        for model in self.metadata["models"]:
            run_id = self.state["child_run_ids"].get(model["model_id"])
            if run_id is not None:
                self._finish_run(run_id, model)
        parent_id = self.state["parent_run_id"]
        if parent_id is None:
            return
        self._finish_run(parent_id, self.metadata)
        if self.state["status"] == "error":
            return
        self.state["status"] = "complete"
        self.save()
        # Metadata is uploaded last, after all local counts/statuses are final.
        for name in ("configuration.json", "results.jsonl", "metadata.json"):
            path = output_dir / name
            if path.exists():
                self._call("log_artifact", parent_id, str(path))
