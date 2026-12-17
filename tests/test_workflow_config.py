"""Central settings work without Scratch access, inference, or MLflow."""

from pathlib import Path

import pytest

from nlp_project.models.config import load_model_config
from nlp_project.workflow_config import load_workflow_config


ROOT = Path(__file__).resolve().parents[1]


def write_config(tmp_path, text=""):
    path = tmp_path / "workflow.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_are_relative_to_config_and_do_not_create_directories(tmp_path):
    # assert tmp_path == "test"
    path = write_config(tmp_path)
    # assert path == "path"
    config = load_workflow_config(path)
    assert config.source == path
    assert (
        config.paths.scratch
        == Path("/scratch/NLP-MapVerse/mlflow-data").expanduser().resolve()
    )
    assert config.paths.images == config.paths.scratch / "data/imgs"
    assert config.paths.runs == config.paths.scratch / "runs"
    assert (
        config.paths.review_csv
        == config.paths.scratch / "data/02-review/resolved_questions.csv"
    )
    assert (
        config.paths.originals_csv == tmp_path / "data/01-source/original_questions.csv"
    )
    assert (
        config.paths.variants_csv == tmp_path / "data/01-source/variant_questions.csv"
    )
    assert config.paths.prepared_data == tmp_path / "data/03-prepared"
    assert config.paths.evaluation_cache == tmp_path / ".cache/evaluation"
    assert config.mlflow.artifacts == config.paths.scratch / "mlflow/artifacts"
    assert config.mlflow.database == tmp_path / ".mlflow/mlflow.db"
    assert config.mlflow.log_file == tmp_path / ".mlflow/server.log"
    assert config.mlflow.experiment == "map-vqa"
    assert config.mlflow.host == "127.0.0.1"
    assert config.mlflow.port == 5000
    assert config.mlflow.tracking_uri == "http://127.0.0.1:5000"
    assert config.mlflow.job_tracking_uri == "http://127.0.0.1:5000"
    assert config.experiment.mode == "pilot"
    assert config.experiment.models_config == tmp_path / "configs/models.toml"
    assert config.evaluation.enabled is True
    assert config.ssh.server == "palladium.fhgr.ch"
    assert config.ssh.user is None
    assert config.ssh.local_port == 5050
    assert config.ssh.remote_host == "127.0.0.1"
    assert list(tmp_path.iterdir()) == [path]


def test_paths_are_independent_of_working_directory(tmp_path, monkeypatch):
    folder = tmp_path / "configuration"
    folder.mkdir()
    absolute = tmp_path / "absolute images"
    write_config(
        folder,
        f'''
[paths]
scratch = "../shared"
images = "{absolute}"
prepared_data = "../prepared"
runs = "../outputs"
evaluation_cache = ".cache"
[mlflow]
artifacts = "../artifacts"
database = "state/mlflow.db"
[experiment]
models_config = "../models.toml"
''',
    )
    monkeypatch.chdir(tmp_path)
    config = load_workflow_config(Path("configuration/workflow.toml"))
    assert config.paths.scratch == tmp_path / "shared"
    assert config.paths.images == absolute
    assert config.paths.prepared_data == tmp_path / "prepared"
    assert config.paths.runs == tmp_path / "outputs"
    assert config.paths.evaluation_cache == folder / ".cache"
    assert config.mlflow.artifacts == tmp_path / "artifacts"
    assert config.mlflow.database == folder / "state/mlflow.db"
    assert config.experiment.models_config == tmp_path / "models.toml"


def test_home_expansion_and_scratch_derived_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = write_config(tmp_path, '[paths]\nscratch = "~/shared"')
    config = load_workflow_config("~/workflow.toml")
    assert config.source == path
    assert config.paths.scratch == tmp_path / "shared"
    assert config.paths.images == tmp_path / "shared/data/imgs"
    assert config.paths.runs == tmp_path / "shared/runs"
    assert config.mlflow.artifacts == tmp_path / "shared/mlflow/artifacts"


def test_all_non_path_settings_and_separate_tracking_endpoints(tmp_path):
    path = write_config(
        tmp_path,
        """
[mlflow]
experiment = "team-experiment"
host = "0.0.0.0"
port = 5100
tracking_uri = "http://127.0.0.1:5050"
job_tracking_uri = "https://tracking.cluster.example/mlflow"
[experiment]
mode = "main"
[evaluation]
enabled = false
[ssh]
server = "login.cluster.example"
user = "reviewer"
local_port = 15000
""",
    )
    config = load_workflow_config(path)
    assert config.mlflow.experiment == "team-experiment"
    assert config.mlflow.port == 5100
    assert config.mlflow.tracking_uri == "http://127.0.0.1:5050"
    assert config.mlflow.job_tracking_uri == "https://tracking.cluster.example/mlflow"
    assert config.experiment.mode == "main"
    assert config.evaluation.enabled is False
    assert config.ssh.server == "login.cluster.example"
    assert config.ssh.user == "reviewer"
    assert config.ssh.local_port == 15000


def test_tracking_defaults_follow_server_not_client_endpoint(tmp_path):
    path = write_config(
        tmp_path,
        """
[mlflow]
host = "::1"
port = 5100
tracking_uri = "http://localhost:5050"
""",
    )
    config = load_workflow_config(path)
    assert config.mlflow.job_tracking_uri == "http://[::1]:5100"


@pytest.mark.parametrize(
    "text,key",
    [
        ('[path]\nscratch = "data"', "workflow.path"),
        ('[paths]\nscrath = "data"', "paths.scrath"),
        ("[mlflow]\nports = 5000", "mlflow.ports"),
        ('[experiment]\nmodel_config = "model.toml"', "experiment.model_config"),
        ("[evaluation]\nenable = true", "evaluation.enable"),
        ('[ssh]\nusername = "user"', "ssh.username"),
        ('paths = "data"', "paths"),
        ("[paths]\n[paths.extra]", "paths.extra"),
        ('[paths]\nscratch = ""', "paths.scratch"),
        ("[paths]\nimages = 42", "paths.images"),
        ('[paths]\nruns = "\\u0000"', "paths.runs"),
        ("[mlflow]\nport = true", "mlflow.port"),
        ("[mlflow]\nlog_file = false", "mlflow.log_file"),
        ('[ssh]\nremote_host = "http://localhost"', "ssh.remote_host"),
        ("[mlflow]\nport = 0", "mlflow.port"),
        ("[mlflow]\nport = 65536", "mlflow.port"),
        ('[mlflow]\nport = "5000"', "mlflow.port"),
        ('[mlflow]\nexperiment = " "', "mlflow.experiment"),
        ('[mlflow]\nhost = "http://localhost"', "mlflow.host"),
        ('[mlflow]\nhost = "localhost:5000"', "mlflow.host"),
        ('[mlflow]\ntracking_uri = "sqlite:///db"', "mlflow.tracking_uri"),
        ('[mlflow]\ntracking_uri = "http://localhost:bad"', "mlflow.tracking_uri"),
        ('[mlflow]\ntracking_uri = "http://localhost:0"', "mlflow.tracking_uri"),
        (
            '[mlflow]\njob_tracking_uri = "http://localhost:65536"',
            "mlflow.job_tracking_uri",
        ),
        (
            '[mlflow]\njob_tracking_uri = "http://host/?query=1"',
            "mlflow.job_tracking_uri",
        ),
        ('[experiment]\nmode = "train"', "experiment.mode"),
        ("[experiment]\nmodels_config = false", "experiment.models_config"),
        ('[evaluation]\nenabled = "true"', "evaluation.enabled"),
        ("[evaluation]\nenabled = 1", "evaluation.enabled"),
        ('[ssh]\nserver = ""', "ssh.server"),
        ('[ssh]\nuser = ""', "ssh.user"),
        ('[ssh]\nuser = "user@host"', "ssh.user"),
        ("[ssh]\nlocal_port = 1.5", "ssh.local_port"),
    ],
)
def test_invalid_values_report_file_and_key(tmp_path, text, key):
    path = write_config(tmp_path, text)
    with pytest.raises(ValueError) as caught:
        load_workflow_config(path)
    assert str(path) in str(caught.value)
    assert key in str(caught.value)


def test_missing_and_malformed_files_have_context(tmp_path):
    missing = tmp_path / "missing.toml"
    with pytest.raises(ValueError, match="missing.toml"):
        load_workflow_config(missing)
    malformed = write_config(tmp_path, "[paths")
    with pytest.raises(ValueError, match="workflow.toml"):
        load_workflow_config(malformed)


def test_example_references_existing_unchanged_model_configuration():
    config = load_workflow_config(ROOT / "configs/workflow.example.toml")
    assert config.experiment.models_config == ROOT / "configs/models.toml"
    assert config.paths.prepared_data == ROOT / "data/03-prepared"
    assert config.paths.evaluation_cache == ROOT / ".cache/evaluation"
    assert config.mlflow.database == ROOT / ".mlflow/mlflow.db"
    assert load_model_config(config.experiment.models_config) == load_model_config(
        ROOT / "configs/models.toml"
    )


def test_statistics_configuration_defaults_and_overrides(tmp_path):
    default = load_workflow_config(write_config(tmp_path)).evaluation.statistics
    assert default.enabled is True and default.seed == 42
    config = load_workflow_config(
        write_config(tmp_path, "[evaluation.statistics]\nenabled = false\nseed = 73\n")
    )
    assert config.evaluation.enabled is True
    assert config.evaluation.statistics.enabled is False
    assert config.evaluation.statistics.seed == 73


@pytest.mark.parametrize(
    "text, message",
    [
        ("[evaluation]\nstatistics = false", "evaluation.statistics"),
        ("[evaluation.statistics]\nseed = true", "evaluation.statistics.seed"),
        ("[evaluation.statistics]\nseed = -1", "evaluation.statistics.seed"),
        ("[evaluation.statistics]\nseed = 1.5", "evaluation.statistics.seed"),
        ('[evaluation.statistics]\nenabled = "true"', "evaluation.statistics.enabled"),
        ("[evaluation.statistics]\nseeds = 42", "evaluation.statistics.seeds"),
    ],
)
def test_invalid_statistics_configuration_is_rejected(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        load_workflow_config(write_config(tmp_path, text))
