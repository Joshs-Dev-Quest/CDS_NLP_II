"""Check CLI entry points before prepared data is available."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize("option", ["--help", "--version"])
def test_information_options_work_without_data(tmp_path, option):
    result = subprocess.run(
        [sys.executable, "-m", "nlp_project", option],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "nlp-project" in result.stdout
    assert result.stderr == ""
    if option == "--help":
        assert "--questions-csv" in result.stdout
        assert "--variants-csv" in result.stdout
        assert "--image-dir" in result.stdout


def test_missing_default_data_produces_clear_error(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "nlp_project"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert "Data loading failed:" in result.stderr
    assert "original_questions.csv" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "data").exists()
