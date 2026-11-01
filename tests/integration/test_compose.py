"""Run with --run-integration, or --run-infrastructure for additional checks."""

from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.integration
def test_compose_mlflow_roundtrip(request: pytest.FixtureRequest) -> None:
    """Reuse the standalone runner, including its resource isolation and cleanup."""
    root = Path(__file__).resolve().parents[2]
    command = [sys.executable, str(root / "scripts/test_integration.py")]
    if request.config.getoption("--run-infrastructure"):
        command.append("--run-infrastructure")
    result = subprocess.run(
        command,
        cwd=root,
        check=False,
    )
    assert result.returncode == 0, (
        "Compose integration checks failed; see runner output"
    )
