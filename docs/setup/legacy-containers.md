# Legacy container tooling

The repository retains its original Compose setup and Docker integration
checks. They are optional infrastructure tooling; the documented local MLflow
and Slurm workflows do not require them. They use PostgreSQL and Docker volumes
instead of the direct local server's SQLite file and `.mlflow/` artifacts.

If maintaining that infrastructure, Docker with Compose and Make are required:

```bash
make env-setup
# Edit .env and set POSTGRES_PASSWORD before starting the database.
make up
make run
make status
make logs
make down
```

`make run` starts the application container's default data-loading command;
it does not submit Slurm jobs or install the optional inference group. Compose
mounts `data/` read-only. `make down` keeps persistent volumes. Keep an existing
PostgreSQL password when reusing its volume.

These explicitly enabled tests use isolated resources:

```bash
make test-integration
make test-infrastructure
```

The second additionally checks ports and persistence. The current CI invokes
the first target. Both use dummy tracking data and mocked inference, never
model weights or GPUs. Their opt-ins are independent of
`make test-mlflow-integration`, which starts MLflow directly without Docker.

Avoid binding this legacy server and the [direct local server](../components/mlflow/local-server.md)
to the same port. `make status`, `make logs`, and `make down` manage Compose
services only; stop the direct server with Ctrl+C in its own terminal.
