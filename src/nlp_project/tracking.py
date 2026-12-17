"""Optional remote tracking settings and lazy MLflow client construction."""

from dataclasses import dataclass
from datetime import datetime
from contextlib import contextmanager
from importlib import import_module
import json
import hashlib
import logging
import os
from pathlib import Path
from threading import RLock
from uuid import UUID, uuid4
from urllib.parse import urlsplit
from nlp_project.run_inputs import artifact_files


@dataclass(frozen=True, kw_only=True)
class TrackingConfig:
    enabled: bool = False
    tracking_uri: str | None = None
    experiment_name: str = "map-vqa-robustness"
    run_name: str | None = None
    timeout_seconds: int = 5

    def __post_init__(self) -> None:
        if (
            type(self.timeout_seconds) is not int
            or not 1 <= self.timeout_seconds <= 300
        ):
            raise ValueError(
                "tracking timeout must be an integer from 1 to 300 seconds"
            )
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
    timeout_seconds: int = 5,
) -> TrackingConfig:
    """Resolve CLI > environment; environment alone never enables tracking."""
    if enabled and tracking_uri is None:
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    return TrackingConfig(
        enabled=enabled,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        run_name=run_name,
        timeout_seconds=timeout_seconds,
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
    with network_policy(config.timeout_seconds):
        return tracking.MlflowClient(tracking_uri=config.tracking_uri)


_NETWORK_LOCK = RLock()


@contextmanager
def network_policy(timeout_seconds):
    """Scope MLflow's documented HTTP limits to synchronous tracking calls."""
    values = {
        "MLFLOW_HTTP_REQUEST_TIMEOUT": str(timeout_seconds),
        "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0",
        "MLFLOW_HTTP_RESPECT_RETRY_AFTER_HEADER": "false",
        "MLFLOW_ARTIFACT_UPLOAD_DOWNLOAD_TIMEOUT": str(timeout_seconds),
        "MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD": "false",
    }
    with _NETWORK_LOCK:
        previous = {key: os.environ.get(key) for key in values}
        os.environ.update(values)
        try:
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def mlflow_status(status: str) -> str:
    """Missing answers and partial failures are failed experiments."""
    if status == "complete":
        return "FINISHED"
    if status in {"interrupted", "pending"}:
        return "KILLED"
    return "FAILED"


def artifact_digest(directory: Path) -> str:
    digest = hashlib.sha256()
    for name in artifact_files(directory):
        digest.update(name.encode())
        with (directory / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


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
            with network_policy(self.state.get("timeout_seconds", 5)):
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

    def _ensure_run(self, experiment_id, role, tags, known_id=None, recover=False):
        if known_id is not None:
            if recover:
                run = self._call("get_run", known_id)
                if run is None:
                    return None
                # Old manifests predate the UUID tag. Verify their provenance
                # before adopting IDs, including when a tunnel URI has changed.
                identity = run.data.tags.get("tracking_execution_id")
                matches = (
                    (
                        identity == self.state["execution_id"]
                        and run.data.tags.get("tracking_role") == role
                    )
                    if identity is not None
                    else (
                        run.data.params.get("input_sha256")
                        == self.metadata["input_sha256"]
                        and run.data.tags.get("local_run_id") == self.metadata["run_id"]
                    )
                )
                if (
                    not matches
                    or str(run.info.experiment_id) != str(experiment_id)
                    or (
                        role != "parent"
                        and run.data.tags.get("mlflow.parentRunId")
                        != self.state["parent_run_id"]
                    )
                    or getattr(run.info, "lifecycle_stage", "active") != "active"
                ):
                    raise ValueError(
                        "saved MLflow run does not match this result directory"
                    )
            return known_id
        if recover:
            matches = self._call(
                "search_runs",
                [experiment_id],
                filter_string=(
                    f"tags.tracking_execution_id = '{self.state['execution_id']}' "
                    f"AND tags.tracking_role = '{role}'"
                ),
                max_results=2,
                run_view_type=3,  # ViewType.ALL: a deleted match must not be recreated
            )
            if self.state["status"] == "error":
                return None
            if len(matches) > 1:
                raise ValueError(
                    "multiple MLflow runs match the saved execution identity"
                )
            if matches:
                if getattr(matches[0].info, "lifecycle_stage", "active") != "active":
                    raise ValueError(
                        "matching MLflow run was deleted; refusing to recreate it"
                    )
                return matches[0].info.run_id
        run = self._call(
            "create_run",
            experiment_id,
            start_time=int(
                datetime.fromisoformat(self.metadata["started_at"]).timestamp() * 1000
            ),
            tags={
                **tags,
                "tracking_execution_id": self.state["execution_id"],
                "tracking_role": role,
            },
        )
        return run.info.run_id if run is not None else None

    def start(self, recover=False):
        state, meta = self.state, self.metadata
        state.setdefault("execution_id", uuid4().hex)
        UUID(state["execution_id"])
        self.save()  # identity precedes any remote mutation, including create_run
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
        parent_id = self._ensure_run(
            experiment_id,
            "parent",
            {**tags, "mlflow.runName": state["run_name"] or meta["run_id"]},
            state["parent_run_id"],
            recover,
        )
        if parent_id is None:
            return
        state["parent_run_id"] = parent_id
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
        self._params(parent_id, common)
        if recover:
            self._call(
                "set_tag",
                parent_id,
                "mlflow.runName",
                state["run_name"] or meta["run_id"],
                synchronous=True,
            )
        for index, model in enumerate(meta["models"]):
            child_id = self._ensure_run(
                experiment_id,
                f"model-{index}",
                {
                    **tags,
                    "mlflow.parentRunId": parent_id,
                    "mlflow.runName": model["model_id"],
                },
                state["child_run_ids"].get(model["model_id"]),
                recover,
            )
            if child_id is None:
                break
            state["child_run_ids"][model["model_id"]] = child_id
            self.save()
            self._params(child_id, common)
            self._params(
                child_id,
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

    def _finish_run(self, run_id, record, *, terminate=True):
        timestamp = int(
            datetime.fromisoformat(self.metadata["finished_at"]).timestamp() * 1000
        )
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
                self._call(
                    "log_metric",
                    run_id,
                    key,
                    record[key],
                    timestamp=timestamp,
                    step=0,
                    synchronous=True,
                )
        if terminate:
            self._call(
                "set_terminated",
                run_id,
                status=mlflow_status(record["status"]),
                end_time=timestamp,
            )

    def finish(self, output_dir: Path):
        try:
            files = artifact_files(output_dir, self.metadata)
        except (OSError, ValueError) as error:
            self.state["status"] = "error"
            self.state["errors"].append(
                {
                    "operation": "validate_input_snapshot",
                    "type": type(error).__name__,
                    "message": str(error),
                }
            )
            self.save()
            return
        for model in self.metadata["models"]:
            run_id = self.state["child_run_ids"].get(model["model_id"])
            if run_id is not None:
                self._finish_run(run_id, model)
        parent_id = self.state["parent_run_id"]
        if parent_id is None:
            return
        # A managed workflow owns the parent's final state after evaluation and
        # publication. A raw upload receipt only acknowledges inference files.
        self._finish_run(
            parent_id,
            self.metadata,
            terminate=not (output_dir / "workflow.json").exists(),
        )
        if self.state["status"] == "error":
            return
        self.state["status"] = "complete"
        self.save()
        # Metadata is uploaded last, after all local counts/statuses are final.
        for name in files:
            path = output_dir / name
            if path.exists():
                if name.startswith("inputs/"):
                    self._call(
                        "log_artifact", parent_id, str(path), artifact_path="inputs"
                    )
                else:
                    self._call("log_artifact", parent_id, str(path))
        if self.state["status"] == "complete" and all(
            (output_dir / name).exists() for name in files
        ):
            # Receipt follows the acknowledged final upload, never precedes it.
            receipt = output_dir / ".mlflow-upload.json"
            temporary = receipt.with_suffix(".tmp")
            temporary.write_text(
                json.dumps({"sha256": artifact_digest(output_dir)}), encoding="utf-8"
            )
            os.replace(temporary, receipt)
