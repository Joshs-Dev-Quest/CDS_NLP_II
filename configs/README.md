# Configuration files

- `workflow.example.toml`: tracked template for paths, MLflow, experiments,
  evaluation/statistics and SSH.
- `workflow.toml`: personal, Git-ignored configuration created by `make config-init`.
- `models.toml`: tracked model revisions, generation and runtime parameters;
  selected through `experiment.models_config` or the existing `--config` flag.

Run `make config-init`, edit `configs/workflow.toml`, then `make config-check`.
Workflow commands select another file with `CONFIG=/path/to/settings.toml` or
`--workflow-config`. Relative paths resolve against the selected file, including
`experiment.models_config`. The template uses `../data`, `../.cache` and
`../.mlflow` to keep these locations at the checkout root.

For an existing root `config.toml`, continue with `CONFIG=config.toml` or migrate
its values to a newly initialized file. Do not just move it: relative paths
must be adjusted for the new directory. Absolute paths and `~` remain unchanged.
The old root `config.toml` remains Git-ignored.

Dependency manifests and tool configuration (`pyproject.toml`, `uv.lock`,
`zensical.toml`, `compose.yaml`, `.github/workflows/`) stay at their tool-defined
locations. Docker-specific dependency files remain under `infra/docker/`.
