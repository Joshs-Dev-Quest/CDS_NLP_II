"""Exercise configuration through real commands, Make, and stubbed Slurm."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock

import pytest

from test_dataset_loading import dataset_files as dataset_files
from test_original_accuracy import saved as saved
from test_review_import import exports as exports
from nlp_project.__main__ import main as experiment_main
from nlp_project.workflow_commands import main
from nlp_project.workflow_cli import check_config
from nlp_project.workflow_config import load_workflow_config


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in (
        "CONFIG",
        "REVIEW_CSV",
        "REVIEW_IMAGE_DIR",
        "REVIEW_OUTPUT_DIR",
        "REVIEW_ORIGINALS_CSV",
        "REVIEW_VARIANTS_CSV",
        "EXPERIMENT_NAME",
        "EXPERIMENT_MODE",
        "EXPERIMENT_TRACKING_URI",
        "MLFLOW_TRACKING_URI",
        "MLFLOW_PORT",
        "SLURM_JOB_ID",
        "SLURM_SUBMIT_DIR",
        "WORKFLOW_PROJECT_ROOT",
    ):
        monkeypatch.delenv(key, raising=False)


def script(folder, name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{folder}" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config_file(tmp_path, files, *, review=None, images=None):
    folder = tmp_path / "settings"
    folder.mkdir(exist_ok=True)
    prepared = folder / "prepared"
    prepared.mkdir(exist_ok=True)
    shutil.copyfile(files["questions"], prepared / "original_questions.csv")
    shutil.copyfile(files["variants"], prepared / "question_variants.csv")
    path = folder / "workflow.toml"
    path.write_text(f"""
[paths]
scratch = "missing-scratch"
images = {json.dumps(str(images or files["images"]))}
prepared_data = "prepared"
originals_csv = {json.dumps(str(files["questions"]))}
variants_csv = {json.dumps(str(files["variants"]))}
review_csv = {json.dumps(str(review or folder / "missing-review.csv"))}
runs = "outputs"
[experiment]
mode = "pilot"
models_config = {json.dumps(str(ROOT / "configs/models.toml"))}
[mlflow]
experiment = "configured-experiment"
port = 5100
tracking_uri = "http://localhost:5101"
job_tracking_uri = "http://cluster.example:5102"
""")
    return path


def test_config_init_refuses_overwrite_and_dangling_symlink(tmp_path, capsys):
    destination = tmp_path / "personal.toml"
    assert main(["config-init", "--workflow-config", str(destination)]) == 0
    original = destination.read_bytes()
    assert original == (ROOT / "configs/workflow.example.toml").read_bytes()
    with pytest.raises(SystemExit):
        main(["config-init", "--workflow-config", str(destination)])
    assert destination.read_bytes() == original
    link = tmp_path / "link.toml"
    link.symlink_to(tmp_path / "absent.toml")
    with pytest.raises(SystemExit):
        main(["config-init", "--workflow-config", str(link)])
    assert not link.exists()
    assert not (tmp_path / "absent.toml").exists()


def test_config_selection_flag_over_environment_and_explicit_missing_error(
    tmp_path, monkeypatch
):
    good = tmp_path / "good.toml"
    good.write_text("")
    monkeypatch.setenv("CONFIG", str(tmp_path / "missing.toml"))
    assert main(["config-check", "--workflow-config", str(good)]) == 0
    with pytest.raises(SystemExit) as error:
        main(["config-check"])
    assert error.value.code == 2
    monkeypatch.setenv("CONFIG", str(good))
    assert main(["config-check"]) == 0


def test_legacy_batch_call_still_runs_without_personal_config(
    dataset_files, tmp_path, monkeypatch, capsys
):
    # Prevent a developer's personal checkout config from affecting this case.
    monkeypatch.setattr("nlp_project.workflow_cli.PROJECT_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    args = [
        "experiment",
        "--mode",
        "smoke",
        "--config",
        str(ROOT / "configs/models.toml"),
        "--questions-csv",
        str(dataset_files["questions"]),
        "--variants-csv",
        str(dataset_files["variants"]),
        "--image-dir",
        str(dataset_files["images"]),
        "--dry-run",
    ]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["input_count"] == 1
    assert result["tracking"]["tracking_uri"] == "http://127.0.0.1:5000"
    assert Path(result["output_dir"]).parent == tmp_path / "runs"


# @pytest.mark.parametrize(
#     "variable,field",
#     [
#         ("REVIEW_CSV", "resolved_csv"),
#         ("REVIEW_ORIGINALS_CSV", "originals_csv"),
#         ("REVIEW_VARIANTS_CSV", "variants_csv"),
#         ("REVIEW_IMAGE_DIR", "image_dir"),
#     ],
# )
# def test_conversion_environment_overrides_config(
#     dataset_files, tmp_path, monkeypatch, variable, field
# ):
#     path = config_file(tmp_path, dataset_files)
#     monkeypatch.chdir(tmp_path)
#     monkeypatch.setenv(variable, "relative-override")
#     module = script("data", "import_reviewed")
#     convert = Mock(return_value={"status": "complete"})
#     monkeypatch.setattr(module, "import_reviews", convert)
#     assert module.main(["--workflow-config", str(path)]) == 0
#     assert convert.call_args.kwargs[field] == tmp_path / "relative-override"


# def test_workflow_experiment_uses_paths_mode_and_client_endpoint(
#     dataset_files, tmp_path, monkeypatch, capsys
# ):
#     path = config_file(tmp_path, dataset_files)
#     caller = tmp_path / "caller"
#     caller.mkdir()
#     monkeypatch.chdir(caller)
#     assert (
#         experiment_main(["--workflow-config", str(path), "--tracking", "--dry-run"])
#         == 0
#     )
#     result = json.loads(capsys.readouterr().out)
#     assert result["mode"] == "pilot"
#     assert result["input_count"] == 4
#     assert Path(result["output_dir"]).parent == path.parent / "outputs"
#     assert result["tracking"]["tracking_uri"] == "http://localhost:5101"
#     assert result["tracking"]["experiment_name"] == "configured-experiment"
#     assert not (path.parent / "outputs").exists()


# def test_job_mode_and_tracking_cli_over_environment_over_config(
#     dataset_files, tmp_path, monkeypatch, capsys
# ):
#     path = config_file(tmp_path, dataset_files)
#     monkeypatch.setenv("CONFIG", str(path))
#     monkeypatch.setenv("SLURM_JOB_ID", "42")
#     assert main(["experiment", "--dry-run"]) == 0
#     plan = json.loads(capsys.readouterr().out)
#     assert plan["tracking"]["tracking_uri"] == "http://cluster.example:5102"
#     assert plan["tracking"]["run_name"] == "pilot-42"
#     assert plan["output_dir"] == str(path.parent / "outputs/pilot-42")
#     monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:6000")
#     monkeypatch.setenv("EXPERIMENT_MODE", "smoke")
#     monkeypatch.setenv("EXPERIMENT_NAME", "env-experiment")
#     assert main(["experiment", "--dry-run"]) == 0
#     plan = json.loads(capsys.readouterr().out)
#     assert plan["mode"] == "smoke"
#     assert plan["tracking"]["tracking_uri"] == "http://localhost:6000"
#     assert plan["tracking"]["experiment_name"] == "env-experiment"
#     monkeypatch.setenv("EXPERIMENT_TRACKING_URI", "http://localhost:6001")
#     assert main(["experiment", "--dry-run"]) == 0
#     assert (
#         json.loads(capsys.readouterr().out)["tracking"]["tracking_uri"]
#         == "http://localhost:6001"
#     )
#     assert (
#         main(
#             [
#                 "experiment",
#                 "--mode",
#                 "pilot",
#                 "--experiment-name",
#                 "cli-experiment",
#                 "--tracking-uri",
#                 "http://localhost:6002",
#                 "--output-dir",
#                 str(tmp_path / "explicit"),
#                 "--run-name",
#                 "explicit",
#                 "--dry-run",
#             ]
#         )
#         == 0
#     )
#     plan = json.loads(capsys.readouterr().out)
#     assert plan["mode"] == "pilot"
#     assert plan["tracking"]["tracking_uri"] == "http://localhost:6002"
#     assert plan["tracking"]["experiment_name"] == "cli-experiment"
#     assert plan["tracking"]["run_name"] == "explicit"
#     assert plan["output_dir"] == str(tmp_path / "explicit")


# def test_conversion_cli_config_environment_and_explicit_paths(
#     exports, tmp_path, monkeypatch, capsys
# ):
#     files, resolved, _ = exports
#     path = config_file(tmp_path, files, review=resolved)
#     module = script("data", "import_reviewed")
#     caller = tmp_path / "caller"
#     caller.mkdir()
#     monkeypatch.chdir(caller)
#     monkeypatch.setenv("REVIEW_OUTPUT_DIR", "from-env")
#     assert module.main(["--workflow-config", str(path)]) == 0
#     json.loads(capsys.readouterr().out)
#     assert (caller / "from-env/original_questions.csv").exists()
#     # Even invalid environment paths lose to explicit flags.
#     monkeypatch.setenv("REVIEW_CSV", "missing.csv")
#     monkeypatch.setenv("REVIEW_ORIGINALS_CSV", "missing.csv")
#     monkeypatch.setenv("REVIEW_VARIANTS_CSV", "missing.csv")
#     monkeypatch.setenv("REVIEW_IMAGE_DIR", "missing-images")
#     assert (
#         module.main(
#             [
#                 "--workflow-config",
#                 str(path),
#                 "--resolved-csv",
#                 str(resolved),
#                 "--originals-csv",
#                 str(files["questions"]),
#                 "--variants-csv",
#                 str(files["variants"]),
#                 "--image-dir",
#                 str(files["images"]),
#                 "--output-dir",
#                 "explicit",
#             ]
#         )
#         == 0
#     )
#     assert (caller / "explicit/question_variants.csv").exists()


# def test_legacy_conversion_keeps_caller_relative_source_defaults(
#     exports, tmp_path, monkeypatch
# ):
#     files, resolved, _ = exports
#     metadata = tmp_path / "data"
#     (metadata / "01-source").mkdir(parents=True)
#     shutil.copyfile(files["questions"], metadata / "01-source/original_questions.csv")
#     shutil.copyfile(files["variants"],  metadata / "01-source/variant_questions.csv")
#     monkeypatch.chdir(tmp_path)
#     assert (
#         script("data", "import_reviewed").main(
#             [
#                 "--resolved-csv",
#                 str(resolved),
#                 "--image-dir",
#                 str(files["images"]),
#                 "--output-dir",
#                 "legacy-output",
#             ]
#         )
#         == 0
#     )
#     assert (tmp_path / "legacy-output/original_questions.csv").exists()


def test_explicit_experiment_data_paths_override_environment(
    dataset_files, tmp_path, monkeypatch, capsys
):
    path = config_file(tmp_path, dataset_files)
    monkeypatch.setenv("REVIEW_OUTPUT_DIR", "missing-data")
    monkeypatch.setenv("REVIEW_IMAGE_DIR", "missing-images")
    assert (
        experiment_main(
            [
                "--workflow-config",
                str(path),
                "--questions-csv",
                str(dataset_files["questions"]),
                "--variants-csv",
                str(dataset_files["variants"]),
                "--image-dir",
                str(dataset_files["images"]),
                "--dry-run",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["input_count"] == 4


@pytest.mark.parametrize(
    "folder_name",
    [["evaluation", "evaluate_metrics"], ["evaluation", "evaluate_original_accuracy"]],
)
def test_evaluation_needs_only_saved_outputs_and_references(
    saved, dataset_files, tmp_path, monkeypatch, capsys, folder_name
):
    path = config_file(tmp_path, dataset_files, images=tmp_path / "inaccessible-images")
    monkeypatch.chdir(tmp_path)
    assert (
        main(
            [
                "config-check",
                "--workflow-config",
                str(path),
                "--use",
                "evaluation",
                "--run-dir",
                str(saved[0]),
                "--questions-csv",
                str(dataset_files["questions"]),
                "--variants-csv",
                str(dataset_files["variants"]),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        script(folder_name[0], folder_name[1]).main(
            [
                "--workflow-config",
                str(path),
                "--run-dir",
                str(saved[0]),
                "--questions-csv",
                str(dataset_files["questions"]),
                *(
                    ["--variants-csv", str(dataset_files["variants"])]
                    if folder_name[1] == "evaluate_metrics"
                    else []
                ),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["tracking"]["status"] == "disabled"
    assert Path(result["output_dir"]).is_dir()
    assert not (path.parent / "missing-scratch").exists()
    with pytest.raises(SystemExit):
        main(["config-check", "--workflow-config", str(path), "--use", "experiment"])


@pytest.mark.parametrize(
    "folder_name",
    [["evaluation", "evaluate_metrics"], ["evaluation", "evaluate_original_accuracy"]],
)
def test_evaluation_tracking_and_reference_overrides(
    dataset_files, tmp_path, monkeypatch, folder_name
):
    path = config_file(tmp_path, dataset_files)
    module = script(folder_name[0], folder_name[1])
    evaluate = Mock(return_value={"tracking": {"status": "complete"}})
    monkeypatch.setattr(module, folder_name[1], evaluate)
    monkeypatch.setenv("REVIEW_OUTPUT_DIR", str(tmp_path / "env-data"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:6000")
    args = [
        "--workflow-config",
        str(path),
        "--run-dir",
        str(tmp_path / "run"),
        "--log-mlflow",
    ]
    assert module.main(args) == 0
    assert evaluate.call_args.kwargs["tracking_uri"] == "http://localhost:6000"
    # Current workflow/environment data must not replace a run's frozen inputs.
    assert evaluate.call_args.kwargs["questions_csv"] is None
    assert (
        module.main(
            args
            + [
                "--tracking-uri",
                "http://localhost:6001",
                "--questions-csv",
                str(dataset_files["questions"]),
            ]
        )
        == 0
    )
    assert evaluate.call_args.kwargs["tracking_uri"] == "http://localhost:6001"
    assert evaluate.call_args.kwargs["questions_csv"] == dataset_files["questions"]


# def test_checks_only_inspect_the_selected_resources(
#     dataset_files, tmp_path, monkeypatch
# ):
#     path = config_file(tmp_path, dataset_files)
#     config = load_workflow_config(path)
#     # No model/GPU loads and no output directory is created by preflight.
#     check_config(config, "experiment")
#     assert not config.paths.runs.exists()
#     with pytest.raises(ValueError, match="missing-review"):
#         check_config(config, "convert")
#     original_access = os.access
#     monkeypatch.setattr(
#         "nlp_project.workflow_cli.os.access",
#         lambda path, mode: False if mode & os.W_OK else original_access(path, mode),
#     )
#     with pytest.raises(ValueError, match="not writable"):
#         check_config(config, "experiment")
#     check_config(config, "syntax")


@pytest.mark.parametrize(
    "env_port,cli_port,expected",
    [(None, None, "5100"), ("5200", None, "5200"), ("bad", "5300", "5300")],
)
def test_server_port_comes_from_shared_resolution(
    dataset_files, tmp_path, monkeypatch, env_port, cli_port, expected
):
    path = config_file(tmp_path, dataset_files)
    monkeypatch.setattr("nlp_project.workflow_commands.PROJECT_ROOT", tmp_path)
    run = Mock(return_value=0)
    monkeypatch.setattr("nlp_project.workflow_commands.start_server", run)
    if env_port is not None:
        monkeypatch.setenv("MLFLOW_PORT", env_port)
    flags = ["--port", cli_port] if cli_port is not None else []
    assert main(["mlflow", "--workflow-config", str(path), *flags]) == 0
    assert run.call_args.args[0].port == int(expected)


def run_make(tmp_path, target, *variables, env=None):
    return subprocess.run(
        [
            "make",
            "--no-print-directory",
            "-f",
            str(ROOT / "Makefile"),
            target,
            f"PYTHON_CMD={sys.executable}",
            f"TRACKING_PYTHON_CMD={sys.executable}",
            *variables,
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
    )


def test_make_config_init_and_check_from_another_directory(tmp_path):
    destination = tmp_path / "custom config.toml"
    result = run_make(tmp_path, "config-init", f"CONFIG={destination}")
    assert result.returncode == 0, result.stderr
    result = run_make(tmp_path, "config-check", f"CONFIG={destination}")
    assert result.returncode == 0, result.stderr
    result = run_make(tmp_path, "config-init", f"CONFIG={destination}")
    assert result.returncode != 0


# def test_make_conversion_from_other_directory(exports, tmp_path):
#     path = config_file(tmp_path, exports[0], review=exports[1])
#     result = run_make(
#         tmp_path, "convert-data", f"CONFIG={path}", "REVIEW_OUTPUT_DIR=converted"
#     )
#     assert result.returncode == 0, result.stderr
#     assert (tmp_path / "converted/original_questions.csv").exists()


def test_make_local_evaluation_from_other_directory(saved, dataset_files, tmp_path):
    path = config_file(tmp_path, dataset_files)
    result = run_make(
        tmp_path,
        "evaluate-local",
        f"CONFIG={path}",
        f"RUN_DIR={saved[0]}",
        f"QUESTIONS_CSV={dataset_files['questions']}",
        f"VARIANTS_CSV={dataset_files['variants']}",
    )
    assert result.returncode == 0, result.stderr


def test_make_submission_passes_absolute_config_and_caller_directory(
    dataset_files, tmp_path
):
    path = config_file(tmp_path, dataset_files)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sbatch = bin_dir / "sbatch"
    sbatch.write_text(
        f'#!{sys.executable}\nimport json, os, sys\nprint(json.dumps({{"argv": sys.argv[1:], "root": os.environ["WORKFLOW_PROJECT_ROOT"], "config": os.environ["CONFIG"], "mode": os.environ["EXPERIMENT_MODE"]}}))\n'
    )
    sbatch.chmod(0o755)
    environment = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
    result = run_make(
        tmp_path,
        "sbatch-experiment",
        "CONFIG=settings/workflow.toml",
        "EXPERIMENT_MODE=smoke",
        env=environment,
    )
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout.splitlines()[-1])
    assert f"--chdir={tmp_path}" in record["argv"]
    assert record["config"] == str(path)
    assert record["argv"][-2:] == ["--workflow-config", str(path)]
    assert record["root"] == str(ROOT)
    assert record["mode"] == "smoke"


# def test_experiment_shell_works_from_another_directory_with_explicit_overrides(
#     dataset_files, tmp_path
# ):
#     path = config_file(tmp_path, dataset_files)
#     bin_dir = tmp_path / "bin"
#     bin_dir.mkdir()
#     srun = bin_dir / "srun"
#     srun.write_text('#!/bin/sh\nexec "$@"\n')
#     srun.chmod(0o755)
#     uv = bin_dir / "uv"
#     uv.write_text(
#         f'#!{sys.executable}\nimport os, sys\nargs = sys.argv[sys.argv.index("python") + 1:]\nos.execv({sys.executable!r}, [{sys.executable!r}, *args])\n'
#     )
#     uv.chmod(0o755)
#     environment = dict(
#         os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", SLURM_JOB_ID="99"
#     )
#     result = subprocess.run(
#         [
#             "bash",
#             str(ROOT / "scripts/slurm/run_experiment.sh"),
#             "--workflow-config",
#             str(path),
#             "--mode",
#             "smoke",
#             "--dry-run",
#         ],
#         cwd=tmp_path,
#         env=environment,
#         text=True,
#         capture_output=True,
#     )
#     assert result.returncode == 0, result.stderr
#     plan = json.loads(result.stdout[: result.stdout.index("\nExperiment exit code:")])
#     assert plan["mode"] == "smoke"
#     assert plan["tracking"]["tracking_uri"] == "http://cluster.example:5102"
#     assert plan["output_dir"] == str(path.parent / "outputs/smoke-99")
