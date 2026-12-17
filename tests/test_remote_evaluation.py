"""Remote reevaluation only writes reports/metrics, never inference artifacts."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_dataset_loading import dataset_files as dataset_files
from test_run_inputs import experiment as experiment
from test_workflow_commands import script
from nlp_project.pipeline import run_experiment
from nlp_project.run_inputs import artifact_files
from nlp_project.evaluation.remote import evaluate_run


@pytest.fixture
def remote_run(experiment, monkeypatch):
    args, _ = experiment
    result = run_experiment(**args)
    metadata = json.loads(result.metadata_path.read_text())
    model_id = metadata["models"][0]["model_id"]
    metadata["tracking"].update(
        parent_run_id="parent",
        child_run_ids={model_id: "child"},
        tracking_uri="http://unreachable-job:5000",
    )
    result.metadata_path.write_text(json.dumps(metadata))
    artifacts = {
        name: (result.output_dir / name).read_bytes()
        for name in artifact_files(result.output_dir)
    }
    client = Mock()
    parent = SimpleNamespace(
        info=SimpleNamespace(experiment_id="experiment"), data=SimpleNamespace(tags={})
    )
    child = SimpleNamespace(
        info=SimpleNamespace(experiment_id="experiment"),
        data=SimpleNamespace(
            tags={"mlflow.parentRunId": "parent"}, params={"model_id": model_id}
        ),
    )
    client.get_run.side_effect = {"parent": parent, "child": child}.__getitem__

    def download(run, name, dst):
        assert run == "parent"
        path = Path(dst) / Path(name).name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(artifacts[name])
        return str(path)

    client.download_artifacts.side_effect = download
    published = {}

    def upload(run, path, artifact_path=None):
        published[f"{artifact_path}/{Path(path).name}"] = Path(path).read_bytes()

    client.log_artifact.side_effect = upload
    uris = []

    def factory(config):
        uris.append(config.tracking_uri)
        return client

    monkeypatch.setattr("nlp_project.evaluation.remote.create_tracking_client", factory)
    monkeypatch.setattr(
        "nlp_project.evaluation.original_accuracy.create_tracking_client", factory
    )
    forbidden = Mock(
        side_effect=AssertionError("reevaluation must not upload the base run")
    )
    monkeypatch.setattr(
        "nlp_project.evaluation.original_accuracy.upload_results", forbidden
    )
    monkeypatch.setattr("nlp_project.upload.upload_results", forbidden)
    return args, artifacts, client, published, uris


def test_remote_evaluation_uses_only_cached_inputs_and_repeats_without_base_writes(
    remote_run, tmp_path
):
    args, artifacts, client, published, uris = remote_run
    before = artifacts.copy()
    for key in ("questions_csv", "variants_csv"):
        args[key].unlink()
    cache = tmp_path / "reviewer/cache"
    result = evaluate_run(
        run_id="parent", tracking_uri="http://localhost:5050", cache_dir=cache
    )
    assert result["tracking"]["status"] == "complete"
    assert Path(result["output_dir"]).is_relative_to(cache)
    report = (Path(result["output_dir"]) / "metrics.json").read_bytes()
    assert len(published) == 5
    assert all(name.startswith("evaluation/metrics/") for name in published)
    assert all(uri == "http://localhost:5050" for uri in uris)
    repeated = evaluate_run(
        run_id="child", tracking_uri="http://localhost:5050", cache_dir=cache
    )
    assert repeated == result
    assert (Path(repeated["output_dir"]) / "metrics.json").read_bytes() == report
    assert artifacts == before
    client.create_run.assert_not_called()
    client.set_terminated.assert_not_called()
    client.log_param.assert_not_called()
    for call in client.set_tag.call_args_list:
        assert call.args[0] == "child"
        assert call.args[1].startswith("metrics_")


def test_remote_identity_mismatch_is_rejected_before_publication(remote_run, tmp_path):
    _, artifacts, client, published, _ = remote_run
    metadata = json.loads(artifacts["metadata.json"])
    metadata["tracking"]["parent_run_id"] = "different-parent"
    artifacts["metadata.json"] = json.dumps(metadata).encode()
    with pytest.raises(ValueError, match="selected parent run"):
        evaluate_run(
            run_id="parent",
            tracking_uri="http://localhost:5050",
            cache_dir=tmp_path / "cache",
        )
    assert not published
    client.create_run.assert_not_called()
    client.log_metric.assert_not_called()


def test_download_failure_does_not_publish_partial_inputs(remote_run, tmp_path):
    _, _, client, published, _ = remote_run
    client.download_artifacts.side_effect = TimeoutError("offline")
    with pytest.raises(ValueError, match="Cannot download.*offline"):
        evaluate_run(
            run_id="parent",
            tracking_uri="http://localhost:5050",
            cache_dir=tmp_path / "cache",
        )
    assert not published
    client.log_metric.assert_not_called()


def test_legacy_remote_run_requires_explicit_references(remote_run, tmp_path):
    args, artifacts, _, _, _ = remote_run
    metadata = json.loads(artifacts["metadata.json"])
    metadata.pop("evaluation_inputs")
    artifacts["metadata.json"] = json.dumps(metadata).encode()
    options = dict(
        run_id="parent",
        tracking_uri="http://localhost:5050",
        cache_dir=tmp_path / "cache",
    )
    with pytest.raises(ValueError, match="Legacy run.*explicitly"):
        evaluate_run(**options)
    assert (
        evaluate_run(
            **options,
            questions_csv=args["questions_csv"],
            variants_csv=args["variants_csv"],
        )["tracking"]["status"]
        == "complete"
    )


def test_run_id_cli_uses_configured_local_cache_and_exclusive_source(
    tmp_path, monkeypatch
):
    config = tmp_path / "config.toml"
    config.write_text(
        '[paths]\nscratch = "unavailable-scratch"\nevaluation_cache = "local-cache"\n[mlflow]\ntracking_uri = "http://localhost:5050"\n'
    )
    module = script("evaluation", "evaluate_metrics")
    evaluate = Mock(return_value={"tracking": {"status": "complete"}})
    monkeypatch.setattr(module, "evaluate_run", evaluate)
    monkeypatch.delenv("EXPERIMENT_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    args = ["--workflow-config", str(config), "--run-id", "parent", "--log-mlflow"]
    assert module.main(args) == 0
    assert evaluate.call_args.kwargs["cache_dir"] == tmp_path / "local-cache"
    assert evaluate.call_args.kwargs["tracking_uri"] == "http://localhost:5050"
    assert not (tmp_path / "unavailable-scratch").exists()
    with pytest.raises(SystemExit) as error:
        module.main([*args, "--run-dir", str(tmp_path)])
    assert error.value.code == 2


def test_run_id_statistics_overrides_and_inapplicable_report(remote_run, tmp_path):
    _, before, client, published, _ = remote_run
    original = before.copy()
    result = evaluate_run(
        run_id="parent",
        tracking_uri="http://localhost:5050",
        cache_dir=tmp_path / "cache",
        statistics_seed=19,
    )
    assert result["statistics"]["status"] == "not_applicable"
    assert result["statistics"]["bootstrap_seed"] == 19
    assert "incomplete_variant_groups" in result["statistics"]["models"][0]["reasons"]
    assert any(name.endswith("/statistics.html") for name in published)
    assert any(
        call.args[1:3] == ("metrics_statistics_status", "not_applicable")
        for call in client.set_tag.call_args_list
    )
    disabled = evaluate_run(
        run_id="parent",
        tracking_uri="http://localhost:5050",
        cache_dir=tmp_path / "cache",
        statistics_enabled=False,
    )
    assert disabled["statistics"]["status"] == "disabled"
    assert disabled["output_dir"] != result["output_dir"]
    assert before == original
    client.create_run.assert_not_called()
    client.set_terminated.assert_not_called()


def test_statistics_cli_flags_override_central_settings(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text("[evaluation.statistics]\nenabled = false\nseed = 73\n")
    module = script("evaluation", "evaluate_metrics")
    evaluate = Mock(return_value={"tracking": {"status": "complete"}})
    monkeypatch.setattr(module, "evaluate_run", evaluate)
    args = ["--workflow-config", str(config), "--run-id", "parent"]
    assert module.main(args) == 0
    assert evaluate.call_args.kwargs["statistics_enabled"] is False
    assert evaluate.call_args.kwargs["statistics_seed"] == 73
    assert module.main([*args, "--statistics", "--statistics-seed", "19"]) == 0
    assert evaluate.call_args.kwargs["statistics_enabled"] is True
    assert evaluate.call_args.kwargs["statistics_seed"] == 19
    monkeypatch.setattr(module, "evaluate_metrics", evaluate)
    assert (
        module.main(
            [
                "--workflow-config",
                str(config),
                "--run-dir",
                str(tmp_path),
                "--statistics",
                "--statistics-seed",
                "19",
            ]
        )
        == 0
    )
    assert evaluate.call_args.kwargs["statistics_enabled"] is True
    assert evaluate.call_args.kwargs["statistics_seed"] == 19
