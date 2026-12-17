"""CLI and experiment validation using prepared fixtures and fake adapters."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_dataset_loading import dataset_files as _dataset_files
from nlp_project.__main__ import main
from nlp_project.data.loader import load_dataset, LoadedDataset
from nlp_project.data.schema import (
    MapType,
    NoiseOperation,
    PerturbationType,
    QuestionVariant,
)
from nlp_project.data.completeness import validate_main_dataset
from nlp_project.models.contracts import ModelOutput

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def prepared_files(tmp_path):
    return _dataset_files.__wrapped__(tmp_path)


def cli_args(files, mode="pilot"):
    return [
        "--mode",
        mode,
        "--questions-csv",
        str(files["questions"]),
        "--variants-csv",
        str(files["variants"]),
        "--image-dir",
        str(files["images"]),
        "--config",
        str(ROOT / "configs/models.toml"),
    ]


@pytest.mark.parametrize("mode,count", [("smoke", 1), ("pilot", 4)])
def test_dry_run_validates_without_loading_or_writing(
    prepared_files, tmp_path, monkeypatch, capsys, mode, count
):
    def forbidden(*args, **kwargs):
        raise AssertionError("dry-run constructed a model")

    monkeypatch.setattr("nlp_project.models.qwen.QwenAdapter", forbidden)
    monkeypatch.setattr("nlp_project.models.internvl.InternVLAdapter", forbidden)
    output = tmp_path / "output"
    assert (
        main(
            cli_args(prepared_files, mode) + ["--dry-run", "--output-dir", str(output)]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["input_count"] == count
    assert plan["expected_results"] == count * 2
    assert not output.exists()


@pytest.mark.parametrize("models", [["qwen"], ["internvl"], ["qwen", "internvl"]])
@pytest.mark.parametrize("tracking_enabled", [False, True])
def test_cli_executes_selected_models_with_fakes(
    prepared_files, tmp_path, monkeypatch, models, tracking_enabled
):
    calls = []

    class Fake:
        def __init__(self, config, generation, runtime):
            self.config = config

        def load(self):
            calls.append((self.config.model_id, "load"))

        def generate(self, request):
            calls.append((self.config.model_id, request.input_id))
            return ModelOutput(raw_answer="answer")

        def close(self):
            calls.append((self.config.model_id, "close"))

    monkeypatch.setattr("nlp_project.models.qwen.QwenAdapter", Fake)
    monkeypatch.setattr("nlp_project.models.internvl.InternVLAdapter", Fake)
    flags = []
    if tracking_enabled:
        client = Mock()
        client.get_experiment_by_name.return_value = SimpleNamespace(
            experiment_id="exp"
        )
        client.create_run.side_effect = [
            SimpleNamespace(info=SimpleNamespace(run_id=f"run-{i}")) for i in range(3)
        ]
        monkeypatch.setattr(
            "nlp_project.models.runner.create_tracking_client", lambda config: client
        )
        flags = [
            "--tracking",
            "--tracking-uri",
            "http://localhost:5050",
            "--run-name",
            "cli-test",
        ]
    output = tmp_path / "output"
    assert (
        main(
            cli_args(prepared_files)
            + ["--models", *models, "--output-dir", str(output)]
            + flags
        )
        == 0
    )
    rows = [
        json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 4 * len(models)
    assert len([c for c in calls if c[1] == "load"]) == len(models)
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["execution_mode"] == "pilot"
    assert metadata["tracking"]["status"] == (
        "complete" if tracking_enabled else "disabled"
    )
    if tracking_enabled:
        assert client.create_run.call_count == 1 + len(models)
        assert metadata["tracking"]["run_name"] == "cli-test"


def test_main_rejects_small_sample(prepared_files):
    with pytest.raises(SystemExit) as error:
        main(cli_args(prepared_files, "main") + ["--dry-run"])
    assert error.value.code == 2


def test_tracking_dry_run_never_imports_mlflow_or_constructs_models(
    prepared_files, monkeypatch, tmp_path, capsys
):
    def forbidden(*args, **kwargs):
        raise AssertionError("dry-run imported MLflow or constructed a model")

    monkeypatch.setattr("nlp_project.tracking.import_module", forbidden)
    monkeypatch.setattr("nlp_project.models.qwen.QwenAdapter", forbidden)
    monkeypatch.setattr("nlp_project.models.internvl.InternVLAdapter", forbidden)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5050")
    output = tmp_path / "tracking-output"
    assert (
        main(
            cli_args(prepared_files)
            + [
                "--tracking",
                "--experiment-name",
                "map-vqa",
                "--run-name",
                "pilot-001",
                "--dry-run",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["tracking"] == {
        "enabled": True,
        "tracking_uri": "http://localhost:5050",
        "experiment_name": "map-vqa",
        "run_name": "pilot-001",
        "timeout_seconds": 5,
    }
    assert not output.exists()


@pytest.mark.parametrize("uri", ["", "sqlite:///runs.db", "http://localhost:bad"])
def test_tracking_dry_run_rejects_invalid_uri(prepared_files, uri):
    with pytest.raises(SystemExit) as error:
        main(
            cli_args(prepared_files)
            + ["--tracking", "--tracking-uri", uri, "--dry-run"]
        )
    assert error.value.code == 2


def test_load_rejects_tracking_flags():
    with pytest.raises(SystemExit) as error:
        main(["--tracking"])
    assert error.value.code == 2


def complete_dataset(files):
    source = load_dataset(files["questions"], files["variants"], files["images"])
    questions, groups, images = [], {}, {}
    for i in range(150):
        q = replace(
            source.questions[0], question_id=str(i), map_type=list(MapType)[i // 50]
        )
        questions.append(q)
        images[q.question_id] = source.image_paths[source.questions[0].question_id]
        groups[q.question_id] = [
            QuestionVariant(
                variant_id=f"{i}:p{j}",
                original_question_id=q.question_id,
                question=q.question,
                reference_answer=q.reference_answer,
                perturbation_type=PerturbationType.PARAPHRASE,
            )
            for j in range(3)
        ] + [
            QuestionVariant(
                variant_id=f"{i}:n{op}",
                original_question_id=q.question_id,
                question=q.question,
                reference_answer=q.reference_answer,
                perturbation_type=PerturbationType.CHARACTER_NOISE,
                noise_operation=op,
            )
            for op in NoiseOperation
        ]
    return LoadedDataset(questions, groups, images)


def test_complete_dataset_and_missing_noise(prepared_files):
    dataset = complete_dataset(prepared_files)
    validate_main_dataset(dataset)
    dataset.variants_by_question["0"].pop()
    with pytest.raises(ValueError, match="noise"):
        validate_main_dataset(dataset)


# def test_main_rejects_uncalibrated_config(prepared_files, monkeypatch):
#     dataset = complete_dataset(prepared_files)
#     monkeypatch.setattr("nlp_project.pipeline.run_pipeline", lambda *args: dataset)
#     with pytest.raises(SystemExit) as error:
#         main(cli_args(prepared_files, "main") + ["--dry-run"])
#     assert error.value.code == 2


def test_main_validated_plan(prepared_files, monkeypatch, tmp_path, capsys):
    dataset = complete_dataset(prepared_files)
    monkeypatch.setattr("nlp_project.pipeline.run_pipeline", lambda *args: dataset)
    config = tmp_path / "calibrated.toml"
    config.write_text(
        (ROOT / "configs/models.toml")
        .read_text()
        .replace("output_limit_provisional = true", "output_limit_provisional = false")
    )
    assert (
        main(cli_args(prepared_files, "main") + ["--config", str(config), "--dry-run"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["expected_results"] == 2100


def test_cli_keeps_default_model_config_without_workflow(
    prepared_files, monkeypatch, capsys
):
    monkeypatch.chdir(ROOT)
    assert main(cli_args(prepared_files)[:-2] + ["--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["input_count"] == 4


def test_workflow_config_supplies_model_path(
    prepared_files, tmp_path, monkeypatch, capsys
):
    # A copied model file makes the test independent of the current directory.
    (tmp_path / "models.toml").write_text((ROOT / "configs/models.toml").read_text())
    workflow = tmp_path / "workflow.toml"
    workflow.write_text('[experiment]\nmodels_config = "models.toml"')
    arguments = cli_args(prepared_files)[:-2]  # omit the explicit model config
    monkeypatch.chdir(tmp_path)
    assert main(arguments + ["--workflow-config", str(workflow), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["input_count"] == 4


def test_explicit_model_config_overrides_workflow_reference(prepared_files, tmp_path):
    workflow = tmp_path / "workflow.toml"
    workflow.write_text('[experiment]\nmodels_config = "missing.toml"')
    assert (
        main(
            cli_args(prepared_files) + ["--workflow-config", str(workflow), "--dry-run"]
        )
        == 0
    )


def test_invalid_workflow_config_is_a_cli_error(tmp_path, capsys):
    workflow = tmp_path / "workflow.toml"
    workflow.write_text('[evaluation]\nenabled = "yes"')
    with pytest.raises(SystemExit) as error:
        main(["--workflow-config", str(workflow)])
    assert error.value.code == 2
    assert "evaluation.enabled" in capsys.readouterr().err
