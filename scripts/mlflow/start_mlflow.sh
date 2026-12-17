#!/bin/bash

project_root="$(cd "$(dirname "$0")/../.." && pwd)" || exit 1
export UV_PROJECT_ENVIRONMENT="$project_root/.venv-mlflow"
exec uv run --project "$project_root" --locked --no-default-groups --group tracking-server \
    python -m nlp_project.workflow_commands mlflow "$@"
