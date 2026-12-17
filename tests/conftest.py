"""Independent opt-ins for direct MLflow tests and legacy Docker checks."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-mlflow-integration",
        action="store_true",
        default=False,
        help="Start a temporary local MLflow server and test fake-adapter tracking.",
    )
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run Docker integration tests (requires a running Docker daemon).",
    )
    parser.addoption(
        "--run-infrastructure",
        action="store_true",
        default=False,
        help="Run integration tests with Docker port and persistence checks.",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    for item in items:
        if item.get_closest_marker("mlflow_integration") and not config.getoption(
            "--run-mlflow-integration"
        ):
            item.add_marker(
                pytest.mark.skip(
                    reason="Use --run-mlflow-integration for the temporary MLflow server"
                )
            )
        if item.get_closest_marker("integration") and not (
            config.getoption("--run-integration")
            or config.getoption("--run-infrastructure")
        ):
            item.add_marker(
                pytest.mark.skip(
                    reason="Use --run-integration to run Docker integration tests"
                )
            )
