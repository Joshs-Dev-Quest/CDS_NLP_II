"""Explicitly enabled HTTP round trips; all inference adapters are fakes."""

import json
import os
from contextlib import contextmanager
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
from nlp_project.run_inputs import artifact_files
from nlp_project.postprocess import complete_workflow
from nlp_project.workflow_state import load_workflow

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
    with running_mlflow_server(hosted_server_config) as server:
        yield server


@contextmanager
def running_mlflow_server(hosted_server_config):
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
    with log_path.open("a") as log:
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
        for name in artifact_files(output):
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
    dataset_files["questions"].write_text("changed source questions")
    dataset_files["variants"].write_text("changed source variants")
    inference_calls = list(calls)
    for _ in range(2):
        evaluation = evaluate_original_accuracy(
            run_dir=output,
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


@pytest.mark.parametrize(
    "scenario",
    ["success", "disabled", "partial_failure", "evaluation_error", "offline"],
)
def test_automatic_workflow_with_real_server(
    mlflow_server, dataset_files, tmp_path, monkeypatch, forbid_real_inference, scenario
):
    uri, client = mlflow_server
    calls = []
    fault = {"evaluation": scenario == "evaluation_error"}

    class Fake:
        def __init__(self, config, generation, runtime):
            self.config = config
            self.count = 0

        def load(self):
            calls.append("load")

        def generate(self, item):
            calls.append("generate")
            self.count += 1
            if (
                scenario == "partial_failure"
                and self.config.model_id.startswith("Qwen")
                and self.count == 1
            ):
                raise RuntimeError("partial inference failure")
            return ModelOutput(raw_answer="4")

        def close(self):
            calls.append("close")

    monkeypatch.setattr("nlp_project.models.qwen.QwenAdapter", Fake)
    monkeypatch.setattr("nlp_project.models.internvl.InternVLAdapter", Fake)
    output = tmp_path / "automatic-run"

    def local_evaluation(**kwargs):
        assert calls.count("close") == 2
        metadata = json.loads((output / "metadata.json").read_text())
        parent_id = metadata["tracking"]["parent_run_id"]
        if parent_id is not None:
            with network_policy(5):
                assert client.get_run(parent_id).info.status in {
                    "RUNNING",
                    "FAILED",
                    "FINISHED",
                }
                # On the first attempt, neither inference artifacts nor a terminal
                # parent state may precede the local evaluation.
                if calls.count("evaluation") == 0:
                    assert client.get_run(parent_id).info.status == "RUNNING"
                    assert not client.list_artifacts(parent_id)
        calls.append("evaluation")
        if fault["evaluation"]:
            raise ValueError("evaluation unavailable")
        return evaluate_metrics(**kwargs)

    monkeypatch.setattr("nlp_project.postprocess.evaluate_metrics", local_evaluation)
    workflow_path = tmp_path / "workflow.toml"
    workflow_path.write_text(
        f"[evaluation]\nenabled = {str(scenario != 'disabled').lower()}\n"
    )
    tracking_uri = uri
    if scenario == "offline":
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        tracking_uri = f"http://127.0.0.1:{port}"
    result = run_experiment(
        questions_csv=dataset_files["questions"],
        variants_csv=dataset_files["variants"],
        image_dir=dataset_files["images"],
        config_path=ROOT / "configs/models.toml",
        output_dir=output,
        mode="pilot",
        postprocess=True,
        workflow_config=load_workflow_config(workflow_path),
        tracking=TrackingConfig(
            enabled=True,
            tracking_uri=tracking_uri,
            experiment_name=f"automatic-{scenario}",
            timeout_seconds=1,
        ),
    )
    state = load_workflow(output)
    assert state["inference"]["status"] == result.status
    assert state["evaluation"]["status"] == (
        "disabled"
        if scenario == "disabled"
        else "error"
        if scenario == "evaluation_error"
        else "complete"
    )
    assert state["upload"]["status"] == (
        "error" if scenario == "offline" else "complete"
    )
    assert result.workflow_status == (
        "complete" if scenario in {"success", "disabled"} else "failed"
    )
    metadata = json.loads(result.metadata_path.read_text())
    original_bytes = {
        name: (output / name).read_bytes()
        for name in ("results.jsonl", "configuration.json", "inputs/manifest.json")
    }
    inference_calls = calls.count("generate")
    if scenario != "offline":
        with network_policy(5):
            parent = client.get_run(metadata["tracking"]["parent_run_id"])
            assert parent.info.status == (
                "FINISHED" if result.workflow_status == "complete" else "FAILED"
            )
            assert parent.data.tags["workflow_status"] == result.workflow_status
            downloaded = client.download_artifacts(
                parent.info.run_id, "workflow.json", str(tmp_path)
            )
            assert (
                json.loads(Path(downloaded).read_text())["status"]
                == result.workflow_status
            )
            if scenario not in {"disabled", "evaluation_error"}:
                child_id = next(iter(metadata["tracking"]["child_run_ids"].values()))
                assert "exact_match" in client.get_run(child_id).data.metrics
    if scenario in {"evaluation_error", "offline"}:
        fault["evaluation"] = False
        resumed = complete_workflow(output, tracking_uri=uri)
        assert resumed["status"] == "complete"
        assert calls.count("generate") == inference_calls
        assert all(
            (output / name).read_bytes() == content
            for name, content in original_bytes.items()
        )
        final = json.loads(result.metadata_path.read_text())["tracking"]
        if scenario == "evaluation_error":
            assert final["parent_run_id"] == metadata["tracking"]["parent_run_id"]
            assert final["child_run_ids"] == metadata["tracking"]["child_run_ids"]
        with network_policy(5):
            parent = client.get_run(final["parent_run_id"])
            assert parent.info.status == "FINISHED"
            assert len(client.search_runs([parent.info.experiment_id])) == 3
    if scenario == "success":
        # The Make recovery path must also work without original CSVs or images.
        dataset_files["questions"].unlink()
        dataset_files["variants"].unlink()
        client_config = tmp_path / "client.toml"
        client_config.write_text(f'[mlflow]\ntracking_uri = "{uri}"\n')
        resumed = subprocess.run(
            [
                "make",
                "--no-print-directory",
                "-f",
                str(ROOT / "Makefile"),
                "resume-workflow",
                f"CONFIG={client_config}",
                f"RUN_DIR={output}",
                f"TRACKING_PYTHON_CMD={sys.executable}",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
            env={
                **os.environ,
                "EXPERIMENT_TRACKING_URI": "",
                "MLFLOW_TRACKING_URI": "",
            },
        )
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        assert load_workflow(output)["status"] == "complete"
        assert all(
            (output / name).read_bytes() == content
            for name, content in original_bytes.items()
        )
        client_config.write_text(
            f'[paths]\nscratch = "unavailable-scratch"\nevaluation_cache = "client-cache"\n[mlflow]\ntracking_uri = "{uri}"\n'
        )
        parent_id = metadata["tracking"]["parent_run_id"]
        base = {
            name: (output / name).read_bytes()
            for name in (*artifact_files(output), "workflow.json")
        }
        reports = []
        for selected_id in (
            parent_id,
            next(iter(metadata["tracking"]["child_run_ids"].values())),
        ):
            reevaluated = subprocess.run(
                [
                    "make",
                    "--no-print-directory",
                    "-f",
                    str(ROOT / "Makefile"),
                    "evaluate",
                    f"CONFIG={client_config}",
                    f"RUN_ID={selected_id}",
                    f"TRACKING_PYTHON_CMD={sys.executable}",
                ],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=30,
                env={
                    **os.environ,
                    "EXPERIMENT_TRACKING_URI": "",
                    "MLFLOW_TRACKING_URI": "",
                },
            )
            assert reevaluated.returncode == 0, reevaluated.stdout + reevaluated.stderr
            report = json.loads(reevaluated.stdout[reevaluated.stdout.index("{\n") :])
            assert report["tracking"]["parent_run_id"] == parent_id
            reports.append(
                (
                    report["output_dir"],
                    (Path(report["output_dir"]) / "metrics.json").read_bytes(),
                )
            )
        assert reports[0] == reports[1]
        assert not (tmp_path / "unavailable-scratch").exists()
        with network_policy(5):
            parent = client.get_run(parent_id)
            assert parent.info.status == "FINISHED"
            assert len(client.search_runs([parent.info.experiment_id])) == 3
            for name, content in base.items():
                downloaded = client.download_artifacts(
                    parent_id, name, str(tmp_path / "verify-base")
                )
                assert Path(downloaded).read_bytes() == content


def test_shared_workflow_survives_server_restart(
    dataset_files, tmp_path, monkeypatch, forbid_real_inference
):
    """Host with fake models, restart, then review from a separate client config."""
    calls = []

    class Fake:
        def __init__(self, config, generation, runtime):
            self.config = config

        def load(self):
            calls.append("load")

        def generate(self, item):
            calls.append("generate")
            return ModelOutput(raw_answer="4")

        def close(self):
            calls.append("close")

    monkeypatch.setattr("nlp_project.models.qwen.QwenAdapter", Fake)
    monkeypatch.setattr("nlp_project.models.internvl.InternVLAdapter", Fake)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    uri = f"http://127.0.0.1:{port}"
    host_config = tmp_path / "host.toml"
    host_config.write_text(f"""[paths]
scratch = "scratch"
[mlflow]
database = "state/mlflow.db"
log_file = "server.log"
port = {port}
""")
    output = tmp_path / "scratch/run"
    with running_mlflow_server(host_config) as (_, client):
        summary = run_experiment(
            questions_csv=dataset_files["questions"],
            variants_csv=dataset_files["variants"],
            image_dir=dataset_files["images"],
            config_path=ROOT / "configs/models.toml",
            output_dir=output,
            mode="pilot",
            postprocess=True,
            workflow_config=load_workflow_config(host_config),
            tracking=TrackingConfig(
                enabled=True, tracking_uri=uri, experiment_name="shared-restart"
            ),
        )
        assert summary.workflow_status == "complete"
        metadata = json.loads(summary.metadata_path.read_text())
        parent_id = metadata["tracking"]["parent_run_id"]
        ids = {parent_id, *metadata["tracking"]["child_run_ids"].values()}
        base = {
            name: (output / name).read_bytes()
            for name in (*artifact_files(output), "workflow.json")
        }
        with network_policy(5):
            before = {run_id: client.get_run(run_id) for run_id in ids}
    previous_log = (tmp_path / "server.log").read_bytes()
    inference_calls = list(calls)
    dataset_files["questions"].unlink()
    dataset_files["variants"].unlink()

    # This is filesystem isolation, not proof of a real second Unix/SSH account.
    reader = tmp_path / "reader"
    reader.mkdir()
    blocked_scratch = reader / "no-scratch-access"
    blocked_scratch.mkdir(mode=0o000)
    client_config = reader / "config.toml"
    client_config.write_text(f'''[paths]
scratch = "no-scratch-access"
evaluation_cache = "cache"
[mlflow]
tracking_uri = "{uri}"
job_tracking_uri = "http://127.0.0.1:1"
''')
    try:
        # Restart with precisely the same database and artifact paths.
        with running_mlflow_server(host_config) as (_, client):
            reports = []
            for _ in range(2):
                result = subprocess.run(
                    [
                        "make",
                        "--no-print-directory",
                        "-f",
                        str(ROOT / "Makefile"),
                        "evaluate",
                        f"CONFIG={client_config}",
                        f"RUN_ID={parent_id}",
                        f"TRACKING_PYTHON_CMD={sys.executable}",
                    ],
                    cwd=reader,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    env={
                        **os.environ,
                        "EXPERIMENT_TRACKING_URI": "",
                        "MLFLOW_TRACKING_URI": "",
                    },
                )
                assert result.returncode == 0, result.stdout + result.stderr
                report = json.loads(result.stdout[result.stdout.index("{\n") :])
                assert report["tracking"]["status"] == "complete"
                report_dir = Path(report["output_dir"])
                assert report_dir.is_relative_to(reader / "cache")
                reports.append((report_dir / "metrics.json").read_bytes())
            assert reports[0] == reports[1]
            with network_policy(5):
                experiment_id = before[parent_id].info.experiment_id
                assert {
                    run.info.run_id for run in client.search_runs([experiment_id])
                } == ids
                for run_id, original in before.items():
                    after = client.get_run(run_id)
                    assert after.info.status == original.info.status == "FINISHED"
                    assert after.info.end_time == original.info.end_time
                    assert after.data.params == original.data.params
                    for key, value in original.data.metrics.items():
                        assert after.data.metrics[key] == pytest.approx(
                            value, rel=0, abs=0, nan_ok=True
                        )
                for name, content in base.items():
                    downloaded = client.download_artifacts(
                        parent_id, name, str(reader / "verify")
                    )
                    assert Path(downloaded).read_bytes() == content
                artifact = f"evaluation/metrics/{report_dir.name}/metrics.json"
                downloaded = client.download_artifacts(
                    parent_id, artifact, str(reader / "verify-report")
                )
                assert Path(downloaded).read_bytes() == reports[-1]
    finally:
        blocked_scratch.chmod(0o700)
    assert list(blocked_scratch.iterdir()) == []
    assert calls == inference_calls
    assert (tmp_path / "server.log").read_bytes().startswith(previous_log)


def test_hypothesis_tests_publish_and_reevaluate_without_base_changes(
    mlflow_server, dataset_files, tmp_path, monkeypatch, forbid_real_inference
):
    import csv
    import math

    from nlp_project.evaluation.remote import evaluate_run

    uri, client = mlflow_server
    # Complete paired designs on the two fixture maps, unlike the short pilot fixture.
    with dataset_files["questions"].open() as stream:
        questions = list(csv.DictReader(stream))
    variants = []
    for q in questions:
        for kind in ("paraphrase", "character_noise"):
            for i, operation in enumerate(("deletion", "duplication", "transposition")):
                variants.append(
                    {
                        "variant_id": f"{q['question_id']}-{kind}-{i}",
                        "original_question_id": q["question_id"],
                        "question": q["question"],
                        "reference_answer": q["reference_answer"],
                        "perturbation_type": kind,
                        "noise_operation": operation
                        if kind == "character_noise"
                        else "",
                        "inverse_relation": "",
                    }
                )
    with dataset_files["variants"].open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(variants[0]))
        writer.writeheader()
        writer.writerows(variants)
    calls = []

    class Fake:
        def __init__(self, config, generation, runtime):
            self.config = config

        def load(self):
            pass

        def generate(self, item):
            calls.append(item)
            return ModelOutput(
                raw_answer="5" if item.perturbation_type == "character_noise" else "4"
            )

        def close(self):
            pass

    monkeypatch.setattr("nlp_project.models.qwen.QwenAdapter", Fake)
    monkeypatch.setattr("nlp_project.models.internvl.InternVLAdapter", Fake)
    config_file = tmp_path / "host.toml"
    config_file.write_text(
        f'[mlflow]\ntracking_uri = "{uri}"\n[evaluation.statistics]\nseed = 19\n'
    )
    summary = run_experiment(
        questions_csv=dataset_files["questions"],
        variants_csv=dataset_files["variants"],
        image_dir=dataset_files["images"],
        config_path=ROOT / "configs/models.toml",
        output_dir=tmp_path / "statistical-run",
        mode="pilot",
        postprocess=True,
        workflow_config=load_workflow_config(config_file),
        tracking=TrackingConfig(
            enabled=True, tracking_uri=uri, experiment_name="statistical-workflow"
        ),
    )
    assert summary.workflow_status == "complete"
    metadata = json.loads(summary.metadata_path.read_text())
    parent_id = metadata["tracking"]["parent_run_id"]
    children = metadata["tracking"]["child_run_ids"].values()
    state = load_workflow(summary.output_dir)
    initial_dir = summary.output_dir / state["evaluation"]["output_dir"]
    initial_statistics = (initial_dir / "statistics.json").read_bytes()
    assert json.loads(initial_statistics)["status"] == "complete"
    base = {
        name: (summary.output_dir / name).read_bytes()
        for name in (*artifact_files(summary.output_dir), "workflow.json")
    }
    with network_policy(5):
        parent = client.get_run(parent_id)
        for child_id in children:
            child = client.get_run(child_id)
            assert child.data.metrics["stats_invariance_difference"] == 1
            assert child.data.metrics["stats_map_count"] == 2
            assert 0.45 < child.data.metrics["stats_p_value"] < 0.55
            assert child.data.tags["metrics_statistics_status"] == "complete"
            assert child.data.tags["metrics_statistics_seed"] == "19"
            assert child.data.tags["metrics_statistics_analysis_role"] == "exploratory"
        downloaded = client.download_artifacts(
            parent_id,
            f"evaluation/metrics/{initial_dir.name}/statistics.json",
            str(tmp_path / "initial"),
        )
        assert Path(downloaded).read_bytes() == initial_statistics
    inference_calls = len(calls)
    dataset_files["questions"].unlink()
    dataset_files["variants"].unlink()
    reader = tmp_path / "reader"
    reader.mkdir()
    reader_config = reader / "config.toml"
    reader_config.write_text(
        f'[paths]\nscratch = "unavailable"\nevaluation_cache = "cache"\n[mlflow]\ntracking_uri = "{uri}"\n[evaluation.statistics]\nseed = 19\n'
    )
    reevaluated = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "-f",
            str(ROOT / "Makefile"),
            "evaluate",
            f"CONFIG={reader_config}",
            f"RUN_ID={parent_id}",
            f"TRACKING_PYTHON_CMD={sys.executable}",
        ],
        cwd=reader,
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "MLFLOW_TRACKING_URI": "", "EXPERIMENT_TRACKING_URI": ""},
    )
    assert reevaluated.returncode == 0, reevaluated.stdout + reevaluated.stderr
    evaluation = json.loads(reevaluated.stdout[reevaluated.stdout.index("{\n") :])
    first_dir = Path(evaluation["output_dir"])
    assert (first_dir / "statistics.json").read_bytes() == initial_statistics
    assert not (reader / "unavailable").exists()
    # A changed seed has a new artifact identity. Disabling and then reselecting
    # an older cached analysis must not leave its MLflow metrics at stale NaN.
    for enabled, seed in ((True, 73), (False, 19), (True, 19), (True, 19)):
        result = evaluate_run(
            run_id=parent_id,
            tracking_uri=uri,
            cache_dir=reader / "cache",
            statistics_enabled=enabled,
            statistics_seed=seed,
        )
        assert result["tracking"]["status"] == "complete"
        report_dir = Path(result["output_dir"])
        assert (report_dir == first_dir) == (enabled and seed == 19)
        with network_policy(5):
            for child_id in children:
                run = client.get_run(child_id)
                assert run.data.tags["metrics_statistics_status"] == (
                    "complete" if enabled else "disabled"
                )
                assert run.data.tags["metrics_statistics_seed"] == str(seed)
                if enabled:
                    assert 0.45 < run.data.metrics["stats_p_value"] < 0.55
                else:
                    assert math.isnan(run.data.metrics["stats_p_value"])
                    assert math.isnan(run.data.metrics["stats_significant"])
            for name in ("statistics.json", "statistics.html"):
                downloaded = client.download_artifacts(
                    parent_id,
                    f"evaluation/metrics/{report_dir.name}/{name}",
                    str(reader / "reports"),
                )
                assert Path(downloaded).read_bytes() == (report_dir / name).read_bytes()
    assert (first_dir / "statistics.json").read_bytes() == initial_statistics
    assert len(calls) == inference_calls
    with network_policy(5):
        assert client.get_run(parent_id).info.end_time == parent.info.end_time
        assert client.get_run(parent_id).info.status == "FINISHED"
        assert len(client.search_runs([parent.info.experiment_id])) == 3
        for name, content in base.items():
            downloaded = client.download_artifacts(
                parent_id, name, str(reader / "base")
            )
            assert Path(downloaded).read_bytes() == content
