#!/bin/bash

# Keep storage in the repository even when launched from another directory.
cd "$(dirname "$0")/.." || exit 1
mkdir -p .mlflow/artifacts || exit 1

export UV_PROJECT_ENVIRONMENT="$PWD/.venv-mlflow"
exec uv run --locked --only-group tracking-server mlflow server \
    --host 127.0.0.1 \
    --port "${MLFLOW_PORT:-5000}" \
    --backend-store-uri "sqlite:///$PWD/.mlflow/mlflow.db" \
    --serve-artifacts \
    --artifacts-destination "$PWD/.mlflow/artifacts" \
    --default-artifact-root mlflow-artifacts:/
