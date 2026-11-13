"""Explicitly enabled HTTP round trips; all inference adapters are fakes."""

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

import pytest

from test_dataset_loading import dataset_files as dataset_files
from nlp_project.evaluation.original_accuracy import evaluate_original_accuracy
from nlp_project.evaluation.metrics import evaluate_metrics
from nlp_project.models.config import load_model_config
from nlp_project.models.contracts import ModelOutput
from nlp_project.pipeline import run_experiment
from nlp_project.tracking import TrackingConfig, network_policy
from nlp_project.upload import upload_results
from nlp_project.workflow_config import load_workflow_config

pytestmark = pytest.mark.mlflow_integration
ROOT = Path(__file__).resolve().parents[2]


def test_connectivity_script_roundtrip(mlflow_server, hosted_server_config):
    uri, client = mlflow_server
    result = subprocess.run(
        [
            sys.executable,
            "scripts/check_mlflow.py",
            "--workflow-config",
            str(hosted_server_config),
            "--job",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        env={
            **os.environ,
            "MLFLOW_DISABLE_AGENT_HINT": "1",
            "SLURM_JOB_ID": "connectivity-test",
            "EXPERIMENT_TRACKING_URI": "",
            "MLFLOW_TRACKING_URI": "",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = json.loads(result.stdout)
    assert output["slurm_job_id"] == "connectivity-test"
    assert output["tracking_uri"] == uri
    with network_policy(5):
        run = client.get_run(output["run_id"])
        assert run.info.status == "FINISHED"
        assert run.data.metrics["connectivity_ok"] == 1.0
        assert run.data.tags["run_kind"] == "connectivity-check"


@pytest.fixture(scope="module")
def hosted_server_config(tmp_path_factory):
    directory = tmp_path_factory.mktemp("hosted-mlflow")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    path = directory / "config.toml"
    path.write_text(f"""
[paths]
scratch = "shared scratch"
[mlflow]
database = "database/mlflow.db"
artifacts = "shared scratch/artifacts"
log_file = "logs/server.log"
port = {port}
tracking_uri = "http://127.0.0.1:1"
job_tracking_uri = "http://127.0.0.1:{port}"
""")
    log = directory / "logs/server.log"
    log.parent.mkdir()
    log.write_text("previous server log\n")
    return path


@pytest.fixture(scope="module")
def mlflow_server(hosted_server_config):
    # Import only after pytest has applied the explicit opt-in marker.
    try:
        from mlflow.tracking import MlflowClient
    except ImportError:
        pytest.fail(
            "Install the tracking-server group or use make test-mlflow-integration"
        )
    config = load_workflow_config(hosted_server_config)
    directory = config.source.parent
    uri = config.mlflow.job_tracking_uri
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith("MLFLOW_")
    }
    environment.update(
        {
            "MLFLOW_DISABLE_AGENT_HINT": "1",
            "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0",
            "MLFLOW_HTTP_REQUEST_TIMEOUT": "5",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "",
        }
    )
    command = [
        sys.executable,
        "-m",
        "nlp_project.workflow_commands",
        "mlflow",
        "--workflow-config",
        str(hosted_server_config),
    ]
    log_path = directory / "launcher.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=directory,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 60
            opener = build_opener(ProxyHandler({}))
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    pytest.fail(
                        f"MLflow exited during startup:\n{log_path.read_text()}"
                    )
                try:
                    with opener.open(uri + "/health", timeout=0.5) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.1)
            else:
                pytest.fail(f"MLflow startup timed out:\n{log_path.read_text()}")
            with network_policy(5):
                client = MlflowClient(tracking_uri=uri)
            yield uri, client
        finally:
            # The CLI spawns a server process. Clean up its entire process group.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)


def test_hosted_storage_and_logs_are_configured(mlflow_server, hosted_server_config):
    config = load_workflow_config(hosted_server_config)
    assert config.mlflow.database.is_file()
    assert config.mlflow.artifacts.is_dir()
    contents = config.mlflow.log_file.read_text()
    assert contents.startswith("previous server log\n")
    assert "Application startup complete" in contents
    assert config.mlflow.database.parent != config.paths.scratch
    assert config.mlflow.artifacts.is_relative_to(config.paths.scratch)


def test_make_client_check_uses_http_without_server_storage_access(
    mlflow_server, tmp_path
):
    uri, client = mlflow_server
    config = tmp_path / "client.toml"
    config.write_text(f'''[paths]
scratch = "unavailable-scratch"
[mlflow]
tracking_uri = "{uri}"
job_tracking_uri = "http://127.0.0.1:1"
''')
    result = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "-f",
            str(ROOT / "Makefile"),
            "mlflow-check",
            f"CONFIG={config}",
            f"TRACKING_PYTHON_CMD={sys.executable}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "EXPERIMENT_TRACKING_URI": "", "MLFLOW_TRACKING_URI": ""},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = json.loads(result.stdout[result.stdout.index("{\n") :])
    assert output["tracking_uri"] == uri
    with network_policy(5):
        assert client.get_run(output["run_id"]).data.metrics["connectivity_ok"] == 1.0
    assert not (tmp_path / "unavailable-scratch").exists()


@pytest.fixture
def forbid_real_inference(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError(
            "integration test attempted to import an inference backend"
        )

    monkeypatch.setattr("nlp_project.models.qwen._import_backend", forbidden)
    monkeypatch.setattr("nlp_project.models.internvl._import_backend", forbidden)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.mark.parametrize("scenario", ["success", "partial_failure", "interrupted"])
def test_pipeline_tracking_and_artifact_roundtrip(
    mlflow_server,
    dataset_files,
    tmp_path,
    monkeypatch,
    forbid_real_inference,
    scenario,
):
    uri, client = mlflow_server
    calls = []

    class FakeAdapter:
        def __init__(self, config, generation, runtime):
            self.config = config
            self.count = 0

        def load(self):
            calls.append((self.config.model_id, "load"))

        def generate(self, item):
            self.count += 1
            is_qwen = self.config.model_id.startswith("Qwen/")
            if is_qwen and scenario == "interrupted" and self.count == 2:
                raise KeyboardInterrupt("test interruption")
            if is_qwen and scenario == "partial_failure":
                if self.count == 1:
                    raise RuntimeError("fake generation failure")
                if self.count == 2:
                    return ModelOutput(raw_answer=" \n")
            return ModelOutput(
                raw_answer="fake answer",
                generated_tokens=3,
                hit_token_limit=is_qwen and self.count == 1,
            )

        def close(self):
            calls.append((self.config.model_id, "close"))

    monkeypatch.setattr("nlp_project.models.qwen.QwenAdapter", FakeAdapter)
    monkeypatch.setattr("nlp_project.models.internvl.InternVLAdapter", FakeAdapter)
    monkeypatch.setenv("SLURM_JOB_ID", "integration-test-job")
    output = tmp_path / "run"
    args = dict(
        questions_csv=dataset_files["questions"],
        variants_csv=dataset_files["variants"],
        image_dir=dataset_files["images"],
        config_path=ROOT / "configs/models.toml",
        mode="pilot",
        output_dir=output,
        tracking=TrackingConfig(
            enabled=True, tracking_uri=uri, experiment_name=f"integration-{scenario}"
        ),
    )
    if scenario == "interrupted":
        with pytest.raises(KeyboardInterrupt, match="test interruption"):
            run_experiment(**args)
    else:
        run_experiment(**args)
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["tracking"]["status"] == "complete", metadata["tracking"]["errors"]
    parent_id = metadata["tracking"]["parent_run_id"]
    config = load_model_config(ROOT / "configs/models.toml")
    with network_policy(5):
        parent = client.get_run(parent_id)
        assert (
            parent.info.status
            == {
                "success": "FINISHED",
                "partial_failure": "FAILED",
                "interrupted": "KILLED",
            }[scenario]
        )
        assert parent.info.artifact_uri.startswith("mlflow-artifacts:/")
        assert parent.data.params["generation.do_sample"] == "false"
        assert parent.data.params["runtime.dtype"] == config.runtime.dtype
        assert parent.data.params["input_sha256"] == metadata["input_sha256"]
        assert parent.data.params["prompt_sha256"] == metadata["prompt_sha256"]
        assert parent.data.tags["slurm_job_id"] == "integration-test-job"
        assert parent.data.metrics["result_count"] == (
            1 if scenario == "interrupted" else 8
        )
        assert parent.data.metrics["missing_count"] == int(
            scenario == "partial_failure"
        )
        assert parent.data.metrics["error_count"] == int(scenario == "partial_failure")
        for index, model in enumerate((config.qwen, config.internvl)):
            child = client.get_run(
                metadata["tracking"]["child_run_ids"][model.model_id]
            )
            assert child.data.tags["mlflow.parentRunId"] == parent_id
            assert child.data.params["model_id"] == model.model_id
            assert child.data.params["revision"] == model.revision
            assert child.data.params["runtime.dtype"] == config.runtime.dtype
            assert child.data.params[
                "preprocessing." + ("min_pixels" if index == 0 else "image_size")
            ]
            assert child.info.status == (
                "KILLED"
                if scenario == "interrupted"
                else "FAILED"
                if scenario == "partial_failure" and index == 0
                else "FINISHED"
            )
            assert child.data.metrics["result_count"] == (
                int(index == 0) if scenario == "interrupted" else 4
            )
            if scenario != "interrupted" or index == 0:
                assert (
                    child.data.metrics["runtime_seconds"]
                    >= child.data.metrics["load_seconds"]
                    >= 0
                )
        for name in ("configuration.json", "results.jsonl", "metadata.json"):
            destination = tmp_path / "downloads" / name
            destination.mkdir(parents=True)
            downloaded = client.download_artifacts(parent_id, name, str(destination))
            assert Path(downloaded).read_bytes() == (output / name).read_bytes()
        # Exercise actual HTTP replay, then verify the hierarchy still has 3 runs.
        (output / ".mlflow-upload.json").unlink()
        assert upload_results(output)["status"] == "uploaded"
        assert upload_results(output)["status"] == "already_uploaded"
        assert len(client.search_runs([parent.info.experiment_id])) == 3
    # Score saved outputs through actual HTTP calls, without another inference.
    inference_calls = list(calls)
    for _ in range(2):
        evaluation = evaluate_original_accuracy(
            run_dir=output,
            questions_csv=dataset_files["questions"],
            log_mlflow=True,
            tracking_uri=uri,
        )
        assert evaluation["tracking"]["status"] == "complete", evaluation
    with network_policy(5):
        for child_id in metadata["tracking"]["child_run_ids"].values():
            child = client.get_run(child_id)
            assert child.data.metrics["original_accuracy"] == 0.0
            assert child.data.metrics["original_count"] == 2
            assert (
                child.data.tags["original_accuracy_comparison"]
                == "normalized-exact-match-v1"
            )
        assert client.get_run(parent_id).info.status == parent.info.status
        assert len(client.search_runs([parent.info.experiment_id])) == 3
        evaluation_path = Path(evaluation["output_dir"])
        artifact = f"evaluation/original_accuracy/{evaluation_path.name}/metrics.json"
        downloaded = client.download_artifacts(parent_id, artifact, str(tmp_path))
        assert (
            Path(downloaded).read_bytes()
            == (evaluation_path / "metrics.json").read_bytes()
        )
    for _ in range(2):
        metrics = evaluate_metrics(
            run_dir=output,
            questions_csv=dataset_files["questions"],
            variants_csv=dataset_files["variants"],
            log_mlflow=True,
            tracking_uri=uri,
        )
        assert metrics["tracking"]["status"] == "complete", metrics
    with network_policy(5):
        for child_id in metadata["tracking"]["child_run_ids"].values():
            child = client.get_run(child_id)
            assert child.data.metrics["paraphrase_invariance_rate"] == 0
            assert child.data.metrics["paraphrase_group_count"] == 2
            assert child.data.metrics["inverse_pair_count"] == 0
            assert child.data.metrics["exact_match_count"] == 4
        evaluation_path = Path(metrics["output_dir"])
        artifact = f"evaluation/metrics/{evaluation_path.name}/answers.jsonl"
        downloaded = client.download_artifacts(parent_id, artifact, str(tmp_path))
        assert (
            Path(downloaded).read_bytes()
            == (evaluation_path / "answers.jsonl").read_bytes()
        )
        assert len(client.search_runs([parent.info.experiment_id])) == 3
    assert calls == inference_calls
    assert (config.qwen.model_id, "close") in calls
    assert ((config.internvl.model_id, "close") in calls) == (scenario != "interrupted")
