# Build from the repository root: docker build -f infra/docker/mlflow.Dockerfile -t nlp-mlflow:dev .
ARG PYTHON_IMAGE=python:3.12.15-slim-bookworm

FROM ghcr.io/astral-sh/uv:0.10.9 AS uv

FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1
WORKDIR /build

# Keep server dependencies independent from the NLP application.
COPY infra/docker/mlflow-requirements.txt ./requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv \
    && uv pip sync --python /opt/venv/bin/python --require-hashes \
        --only-binary :all: requirements.txt

FROM ${PYTHON_IMAGE} AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    MLFLOW_BACKEND_STORE_URI=sqlite:////mlflow/mlflow.db

RUN groupadd --gid 10001 mlflow \
    && useradd --uid 10001 --gid mlflow --create-home --shell /usr/sbin/nologin mlflow \
    && mkdir -p /mlflow/artifacts \
    && chown -R mlflow:mlflow /mlflow

COPY --from=builder /opt/venv /opt/venv
WORKDIR /mlflow
USER 10001:10001
EXPOSE 5000

# Override MLFLOW_BACKEND_STORE_URI at runtime to use PostgreSQL.
# Mount persistent storage at /mlflow; credentials must not be built into the image.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:5000/health', timeout=3).close()"]
ENTRYPOINT ["mlflow"]
CMD ["server", "--host", "0.0.0.0", "--port", "5000", "--serve-artifacts", "--artifacts-destination", "/mlflow/artifacts"]
