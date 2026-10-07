# CDS NLP II

NLP experiments and pipelines with Hugging Face Transformers.

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync --locked
uv run --locked python -m nlp_project
```

The entry point currently prints a readiness message; no NLP pipeline is configured yet.

## Docker Compose

With Docker running, copy `.env.example` to `.env` and set a local database password.

```bash
docker compose up -d --build --wait
docker compose run --rm --build app
docker compose down
```

MLflow is available at http://localhost:5000 (change `MLFLOW_PORT` in `.env` if needed).
PostgreSQL is accessible only within the Compose network. The app runs on demand.
Database and artifact volumes survive `down`; `down -v` deletes them.
Database credentials in `.env` initialize a new volume; changing them later does
not update an existing database user.
