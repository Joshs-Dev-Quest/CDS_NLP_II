"""Opt in to tests that build images and start Docker containers."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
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
    if config.getoption("--run-integration") or config.getoption(
        "--run-infrastructure"
    ):
        return
    skip = pytest.mark.skip(
        reason="Use --run-integration to run Docker integration tests"
    )
    for item in items:
        if item.get_closest_marker("integration"):
            item.add_marker(skip)
