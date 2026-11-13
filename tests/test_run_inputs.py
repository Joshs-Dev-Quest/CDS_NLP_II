"""Frozen sources survive changes, missing originals, and upload retries."""

import json
from pathlib import Path

import pytest

from test_dataset_loading import dataset_files as dataset_files
from test_upload import remote as remote
from nlp_project.evaluation.metrics import evaluate_metrics
from nlp_project.evaluation.original_accuracy import evaluate_original_accuracy
from nlp_project.models.contracts import ModelOutput
from nlp_project.pipeline import run_experiment, run_pipeline
from nlp_project.run_inputs import (
    SOURCES,
    MANIFEST,
    artifact_files,
    sha256,
    validate_snapshot,
)
from nlp_project.upload import upload_results
from nlp_project.tracking import TrackingConfig


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def experiment(tmp_path, dataset_files, monkeypatch):
    model_path = tmp_path / "models.toml"
    model_path.write_bytes((ROOT / "configs/models.toml").read_bytes())
    original = {
        SOURCES[0]: dataset_files["questions"].read_bytes(),
        SOURCES[1]: dataset_files["variants"].read_bytes(),
        SOURCES[2]: model_path.read_bytes(),
    }
    output = tmp_path / "run"

    class Fake:
        def __init__(self, config, generation, runtime):
            self.config = config

        def load(self):
            # Sources, hashes and effective configuration exist before loading.
            assert validate_snapshot(output)["schema_version"] == 1
            assert all(
                (output / name).read_bytes() == content
                for name, content in original.items()
            )

        def generate(self, request):
            return ModelOutput(raw_answer="4")

        def close(self):
            pass

    monkeypatch.setattr("nlp_project.models.qwen.QwenAdapter", Fake)
    monkeypatch.setattr("nlp_project.models.internvl.InternVLAdapter", Fake)
    args = dict(
        questions_csv=dataset_files["questions"],
        variants_csv=dataset_files["variants"],
        image_dir=dataset_files["images"],
        config_path=model_path,
        output_dir=output,
        mode="pilot",
        models=("qwen",),
    )
    return args, original


def test_source_changes_after_capture_do_not_change_inference_or_snapshots(
    experiment, monkeypatch
):
    args, original = experiment

    def change_sources(*values):
        for key in ("questions_csv", "variants_csv", "config_path"):
            args[key].write_text("replaced while starting inference")
        return run_pipeline(*values)

    monkeypatch.setattr("nlp_project.pipeline.run_pipeline", change_sources)
    result = run_experiment(**args)
    assert result.status == "complete"
    manifest = validate_snapshot(result.output_dir)
    for name, content in original.items():
        assert (result.output_dir / name).read_bytes() == content
        assert manifest["files"][name] == {
            "sha256": sha256(content),
            "size_bytes": len(content),
        }
    configuration = json.loads((result.output_dir / "configuration.json").read_text())
    assert configuration["schema_version"] == 1
    assert configuration["experiment"]["selected_models"] == ["qwen"]
    assert configuration["execution_mode"] == "pilot"
    assert configuration["models"][0]["model_id"].startswith("Qwen/")
    assert configuration["generation"]["max_new_tokens"] == 1024
    # The model saw the original questions, not the files overwritten above.
    rows = [json.loads(line) for line in result.results_path.read_text().splitlines()]
    assert len(rows) == 4
    assert all(row["question"] != "replaced while starting inference" for row in rows)
    assert evaluate_metrics(run_dir=result.output_dir)["models"]


def test_evaluation_is_identical_after_sources_change_or_disappear(experiment):
    args, original = experiment
    result = run_experiment(**args)
    first = evaluate_metrics(run_dir=result.output_dir)
    first_report = (Path(first["output_dir"]) / "metrics.json").read_bytes()
    for key in ("questions_csv", "variants_csv", "config_path"):
        args[key].write_text("new dataset or model configuration")
        args[key].unlink()
    second = evaluate_metrics(run_dir=result.output_dir)
    assert first == second
    assert (Path(second["output_dir"]) / "metrics.json").read_bytes() == first_report
    assert evaluate_original_accuracy(run_dir=result.output_dir)["models"]
    assert all(
        (result.output_dir / name).read_bytes() == content
        for name, content in original.items()
    )


def test_snapshot_overrides_must_match_frozen_sources(experiment):
    args, _ = experiment
    result = run_experiment(**args)
    evaluate_metrics(
        run_dir=result.output_dir,
        questions_csv=args["questions_csv"],
        variants_csv=args["variants_csv"],
    )
    args["questions_csv"].write_text("different references")
    with pytest.raises(ValueError, match="Explicit CSV differs"):
        evaluate_metrics(run_dir=result.output_dir, questions_csv=args["questions_csv"])


@pytest.mark.parametrize("damaged", [*SOURCES, MANIFEST, "configuration.json"])
def test_corruption_is_rejected_even_with_upload_receipt(experiment, remote, damaged):
    args, _ = experiment
    result = run_experiment(**args)
    assert (
        upload_results(result.output_dir, tracking_uri="http://localhost:5050")[
            "status"
        ]
        == "uploaded"
    )
    remote[2].reset_mock()
    (result.output_dir / damaged).write_text("corrupted")
    with pytest.raises(ValueError, match="snapshot"):
        evaluate_metrics(run_dir=result.output_dir)
    with pytest.raises(ValueError, match="snapshot"):
        upload_results(result.output_dir, tracking_uri="http://localhost:5050")
    remote[2].assert_not_called()


def test_missing_snapshot_does_not_fall_back_to_supplied_sources(experiment):
    args, _ = experiment
    result = run_experiment(**args)
    (result.output_dir / SOURCES[0]).unlink()
    with pytest.raises(ValueError, match="Invalid input snapshot"):
        evaluate_metrics(
            run_dir=result.output_dir,
            questions_csv=args["questions_csv"],
            variants_csv=args["variants_csv"],
        )


def test_snapshot_retry_upload_preserves_ids_and_uses_inputs_artifact_path(
    experiment, remote
):
    args, _ = experiment
    result = run_experiment(**args)
    client, runs, factory = remote
    original_bytes = {
        name: (result.output_dir / name).read_bytes()
        for name in (*SOURCES, MANIFEST, "configuration.json")
    }
    client.log_artifact.side_effect = TimeoutError("offline")
    assert (
        upload_results(result.output_dir, tracking_uri="http://localhost:5050")[
            "status"
        ]
        == "error"
    )
    ids = json.loads(result.metadata_path.read_text())["tracking"]
    client.log_artifact.side_effect = None
    client.log_artifact.reset_mock()
    assert (
        upload_results(result.output_dir, tracking_uri="http://localhost:5050")[
            "status"
        ]
        == "uploaded"
    )
    actual = {
        f"{call.kwargs['artifact_path']}/{Path(call.args[1]).name}"
        if call.kwargs.get("artifact_path")
        else Path(call.args[1]).name
        for call in client.log_artifact.call_args_list
    }
    assert actual == set(artifact_files(result.output_dir))
    assert len(runs) == 2
    current = json.loads(result.metadata_path.read_text())["tracking"]
    assert current["parent_run_id"] == ids["parent_run_id"]
    assert current["child_run_ids"] == ids["child_run_ids"]
    assert all(
        (result.output_dir / name).read_bytes() == content
        for name, content in original_bytes.items()
    )
    factory.reset_mock()
    assert (
        upload_results(result.output_dir, tracking_uri="http://localhost:5050")[
            "status"
        ]
        == "already_uploaded"
    )
    factory.assert_not_called()


def test_normal_tracking_also_uploads_snapshots_before_metadata(
    experiment, remote, monkeypatch
):
    args, _ = experiment
    client = remote[0]
    monkeypatch.setattr(
        "nlp_project.models.runner.create_tracking_client", lambda config: client
    )
    result = run_experiment(
        **args,
        tracking=TrackingConfig(enabled=True, tracking_uri="http://localhost:5050"),
    )
    names = [Path(call.args[1]).name for call in client.log_artifact.call_args_list]
    assert names[-1] == "metadata.json"
    assert "manifest.json" in names
    assert (
        json.loads(result.metadata_path.read_text())["tracking"]["status"] == "complete"
    )


def test_legacy_runs_require_explicit_csvs(experiment):
    args, _ = experiment
    result = run_experiment(**args)
    # Reconstruct a pre-snapshot run without changing any inference data.
    metadata = json.loads(result.metadata_path.read_text())
    metadata.pop("evaluation_inputs")
    result.metadata_path.write_text(json.dumps(metadata))
    for path in (result.output_dir / "inputs").iterdir():
        path.unlink()
    (result.output_dir / "inputs").rmdir()
    with pytest.raises(
        ValueError, match="Legacy run.*--questions-csv and --variants-csv"
    ):
        evaluate_metrics(run_dir=result.output_dir)
    assert evaluate_metrics(
        run_dir=result.output_dir,
        questions_csv=args["questions_csv"],
        variants_csv=args["variants_csv"],
    )["models"]
    with pytest.raises(ValueError, match="Legacy run.*--questions-csv"):
        evaluate_original_accuracy(run_dir=result.output_dir)
