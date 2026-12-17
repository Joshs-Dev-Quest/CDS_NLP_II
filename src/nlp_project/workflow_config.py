"""Read workflow settings without filesystem writes, network, or model imports.

Paths (including defaults) are relative to the configuration file, not the
working directory. Loading does not require any configured data path to exist.
"""

from dataclasses import dataclass, field
from ipaddress import ip_address
from pathlib import Path
import re
import tomllib
from urllib.parse import urlsplit

from nlp_project.evaluation.statistics import DEFAULT_SEED


@dataclass(frozen=True, kw_only=True)
class PathsConfig:
    scratch: Path
    review_csv: Path
    originals_csv: Path
    variants_csv: Path
    images: Path
    prepared_data: Path
    runs: Path
    evaluation_cache: Path
    source_originals_csv: Path


@dataclass(frozen=True, kw_only=True)
class MLflowConfig:
    experiment: str
    artifacts: Path
    database: Path
    log_file: Path
    host: str
    port: int
    tracking_uri: str
    job_tracking_uri: str


@dataclass(frozen=True, kw_only=True)
class ExperimentConfig:
    mode: str
    models_config: Path


@dataclass(frozen=True, kw_only=True)
class StatisticsConfig:
    enabled: bool = True
    seed: int = DEFAULT_SEED

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("evaluation.statistics.enabled must be a boolean")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError(
                "evaluation.statistics.seed must be a non-negative integer"
            )


@dataclass(frozen=True, kw_only=True)
class EvaluationConfig:
    enabled: bool = True
    statistics: StatisticsConfig = field(default_factory=StatisticsConfig)


def statistics_config(value):
    return StatisticsConfig(
        **_table(value, "evaluation.statistics", {"enabled", "seed"})
    )


@dataclass(frozen=True, kw_only=True)
class SSHConfig:
    server: str
    user: str | None
    local_port: int
    remote_host: str


@dataclass(frozen=True, kw_only=True)
class WorkflowConfig:
    source: Path
    paths: PathsConfig
    mlflow: MLflowConfig
    experiment: ExperimentConfig
    evaluation: EvaluationConfig
    ssh: SSHConfig


def _table(value, name, allowed):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a TOML table")
    unknown = value.keys() - allowed
    if unknown:
        keys = ", ".join(f"{name}.{key}" for key in sorted(unknown))
        raise ValueError(f"unknown configuration key(s): {keys}")
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def _path(value, name, base):
    value = _text(value, name)
    try:
        path = Path(value).expanduser()
        return (base / path).resolve()
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"{name}: cannot resolve path: {error}") from error


def _port(value, name):
    if type(value) is not int or not 1 <= value <= 65535:
        raise ValueError(f"{name} must be an integer from 1 to 65535")
    return value


def _host(value, name):
    value = _text(value, name)
    try:
        ip_address(value)
        return value
    except ValueError:
        pass
    labels = value.removesuffix(".").split(".")
    if len(value) > 253 or not all(
        re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
        for label in labels
    ):
        raise ValueError(f"{name} must be a hostname or IP address")
    return value


def _uri(value, name):
    value = _text(value, name)
    try:
        parsed = urlsplit(value)
        valid = (
            parsed.scheme in {"http", "https"}
            and bool(parsed.hostname)
            and not any(c.isspace() for c in value)
            and not parsed.query
            and not parsed.fragment
            and (parsed.port is None or 1 <= parsed.port <= 65535)
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be an HTTP(S) server URL with a valid port")
    return value


def load_workflow_config(path: str | Path = "configs/workflow.toml") -> WorkflowConfig:
    """Load strict settings; omitted sections/keys use the documented defaults.

    Model settings remain in the separately referenced models_config file.
    That file is validated by load_model_config when inference is requested.
    No environment variables are interpolated or implicitly read here.
    """
    source = Path(path).expanduser().resolve()
    try:
        with source.open("rb") as stream:
            data = tomllib.load(stream)
    except (OSError, ValueError) as error:
        raise ValueError(
            f"Cannot read workflow configuration {source}: {error}"
        ) from error
    try:
        return _load(data, source)
    except ValueError as error:
        raise ValueError(f"Invalid workflow configuration {source}: {error}") from error


def default_workflow_config(base: str | Path) -> WorkflowConfig:
    """Resolve built-in defaults against a directory without reading a file."""
    return _load({}, Path(base).expanduser().resolve() / "config.toml")


def _load(data, source):
    sections = {
        "paths": {
            "scratch",
            "review_csv",
            "originals_csv",
            "variants_csv",
            "images",
            "prepared_data",
            "runs",
            "evaluation_cache",
            "source_originals_csv",
        },
        "mlflow": {
            "experiment",
            "artifacts",
            "database",
            "log_file",
            "host",
            "port",
            "tracking_uri",
            "job_tracking_uri",
        },
        "experiment": {"mode", "models_config"},
        "evaluation": {"enabled", "statistics"},
        "ssh": {"server", "user", "local_port", "remote_host"},
    }
    _table(data, "workflow", sections.keys())
    tables = {
        name: _table(data.get(name, {}), name, allowed)
        for name, allowed in sections.items()
    }
    base = source.parent
    paths = tables["paths"]
    scratch = _path(
        paths.get("scratch", "/scratch/NLP-MapVerse/mlflow-data"), "paths.scratch", base
    )
    resolved_paths = PathsConfig(
        scratch=scratch,
        review_csv=_path(
            paths.get(
                "review_csv", str(scratch / "data/02-review/resolved_questions.csv")
            ),
            "paths.review_csv",
            base,
        ),
        originals_csv=_path(
            paths.get("originals_csv", "data/01-source/original_questions.csv"),
            "paths.originals_csv",
            base,
        ),
        variants_csv=_path(
            paths.get("variants_csv", "data/01-source/variant_questions.csv"),
            "paths.variants_csv",
            base,
        ),
        images=_path(
            paths.get("images", str(scratch / "data/imgs")), "paths.images", base
        ),
        prepared_data=_path(
            paths.get("prepared_data", "data/03-prepared"),
            "paths.prepared_data",
            base,
        ),
        runs=_path(paths.get("runs", str(scratch / "runs")), "paths.runs", base),
        evaluation_cache=_path(
            paths.get("evaluation_cache", ".cache/evaluation"),
            "paths.evaluation_cache",
            base,
        ),
        source_originals_csv=_path(
            paths.get("source_originals_csv", "data/01-source/original_questions.csv"),
            "paths.source_originals_csv",
            base,
        ),
    )
    mlflow = tables["mlflow"]
    host = _host(mlflow.get("host", "127.0.0.1"), "mlflow.host")
    port = _port(mlflow.get("port", 5000), "mlflow.port")
    # Brackets are required for IPv6 URLs; binding hosts remain unbracketed.
    url_host = f"[{host}]" if ":" in host else host
    default_uri = f"http://{url_host}:{port}"
    resolved_mlflow = MLflowConfig(
        experiment=_text(mlflow.get("experiment", "map-vqa"), "mlflow.experiment"),
        artifacts=_path(
            mlflow.get("artifacts", str(scratch / "mlflow/artifacts")),
            "mlflow.artifacts",
            base,
        ),
        database=_path(
            mlflow.get("database", ".mlflow/mlflow.db"), "mlflow.database", base
        ),
        log_file=_path(
            mlflow.get("log_file", ".mlflow/server.log"), "mlflow.log_file", base
        ),
        host=host,
        port=port,
        tracking_uri=_uri(
            mlflow.get("tracking_uri", default_uri), "mlflow.tracking_uri"
        ),
        job_tracking_uri=_uri(
            mlflow.get("job_tracking_uri", default_uri), "mlflow.job_tracking_uri"
        ),
    )
    experiment = tables["experiment"]
    mode = experiment.get("mode", "pilot")
    if mode not in ("smoke", "pilot", "main"):
        raise ValueError("experiment.mode must be smoke, pilot, or main")
    resolved_experiment = ExperimentConfig(
        mode=mode,
        models_config=_path(
            experiment.get("models_config", "configs/models.toml"),
            "experiment.models_config",
            base,
        ),
    )
    enabled = tables["evaluation"].get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("evaluation.enabled must be a boolean (true or false)")
    ssh = tables["ssh"]
    user = ssh.get("user")
    if "user" in ssh:
        user = _text(user, "ssh.user")
        if user.startswith("-") or any(c.isspace() or c in "/@" for c in user):
            raise ValueError("ssh.user must be an SSH username")
    return WorkflowConfig(
        source=source,
        paths=resolved_paths,
        mlflow=resolved_mlflow,
        experiment=resolved_experiment,
        evaluation=EvaluationConfig(
            enabled=enabled,
            statistics=statistics_config(tables["evaluation"].get("statistics", {})),
        ),
        ssh=SSHConfig(
            server=_host(ssh.get("server", "palladium.fhgr.ch"), "ssh.server"),
            user=user,
            local_port=_port(ssh.get("local_port", 5050), "ssh.local_port"),
            remote_host=_host(ssh.get("remote_host", "127.0.0.1"), "ssh.remote_host"),
        ),
    )
