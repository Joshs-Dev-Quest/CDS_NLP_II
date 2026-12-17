"""Tracking preflight and client construction without MLflow or networking."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nlp_project.tracking import (
    TrackingConfig,
    create_tracking_client,
    resolve_tracking_config,
)


def test_disabled_ignores_environment_and_never_imports_client(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///unrelated.db")
    forbidden = Mock(side_effect=AssertionError("imported optional client"))
    monkeypatch.setattr("nlp_project.tracking.import_module", forbidden)
    config = resolve_tracking_config()
    assert config == TrackingConfig()
    assert create_tracking_client(config) is None
    forbidden.assert_not_called()


def test_environment_resolution_and_cli_precedence(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5050")
    assert resolve_tracking_config(enabled=True).tracking_uri == "http://localhost:5050"
    config = resolve_tracking_config(
        enabled=True,
        tracking_uri="https://example.org/mlflow",
        experiment_name="map-vqa",
        run_name="pilot-001",
    )
    assert config.tracking_uri == "https://example.org/mlflow"
    assert config.experiment_name == "map-vqa"
    assert config.run_name == "pilot-001"


def test_enabled_requires_explicit_endpoint(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(ValueError, match="MLFLOW_TRACKING_URI"):
        resolve_tracking_config(enabled=True)


@pytest.mark.parametrize(
    "uri",
    [
        "",
        "localhost:5000",
        "file:///tmp/runs",
        "sqlite:///runs.db",
        "http://",
        "http://localhost:invalid",
        "http://localhost:65536",
        "http://localhost:0",
        "http://local host",
        "http://[invalid",
        "http://localhost/#fragment",
        "http://localhost/?query=1",
    ],
)
def test_invalid_server_uri(uri):
    with pytest.raises(ValueError, match="HTTP"):
        TrackingConfig(enabled=True, tracking_uri=uri)


@pytest.mark.parametrize("field", ["experiment_name", "run_name"])
@pytest.mark.parametrize("value", ["", "   ", 42])
def test_invalid_names(field, value):
    with pytest.raises(ValueError, match=field):
        TrackingConfig(**{field: value})


def test_explicit_client_uri_without_logging_or_global_state(monkeypatch):
    client = Mock()
    constructor = Mock(return_value=client)
    importer = Mock(return_value=SimpleNamespace(MlflowClient=constructor))
    monkeypatch.setattr("nlp_project.tracking.import_module", importer)
    config = TrackingConfig(enabled=True, tracking_uri="http://localhost:5050")
    assert create_tracking_client(config) is client
    importer.assert_called_once_with("mlflow.tracking")
    constructor.assert_called_once_with(tracking_uri=config.tracking_uri)
    assert client.mock_calls == []


def test_missing_optional_dependency_has_install_instructions(monkeypatch):
    monkeypatch.setattr(
        "nlp_project.tracking.import_module",
        Mock(side_effect=ModuleNotFoundError("missing", name="mlflow")),
    )
    with pytest.raises(ValueError, match="--group tracking"):
        create_tracking_client(
            TrackingConfig(enabled=True, tracking_uri="http://localhost:5050")
        )


def test_broken_transitive_dependency_is_not_reported_as_missing_mlflow(monkeypatch):
    monkeypatch.setattr(
        "nlp_project.tracking.import_module",
        Mock(side_effect=ModuleNotFoundError("missing", name="other_dependency")),
    )
    with pytest.raises(ModuleNotFoundError):
        create_tracking_client(
            TrackingConfig(enabled=True, tracking_uri="http://localhost:5050")
        )
