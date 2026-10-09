"""Run with: uv run --locked pytest --run-integration -s."""

from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.integration
def test_compose_mlflow_roundtrip_and_persistence() -> None:
    """Reuse the standalone runner, including its resource isolation and cleanup."""
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, str(root / "scripts/test_integration.py")],
        cwd=root,
        check=False,
    )
    assert result.returncode == 0, (
        "Compose integration checks failed; see runner output"
    )
