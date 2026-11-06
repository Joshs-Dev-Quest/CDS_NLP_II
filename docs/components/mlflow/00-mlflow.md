# MLflow

The experiment runner executes models and saves results on the GPU server.
MLflow on your computer stores a second copy for browsing and comparison.
SQLite records and artifacts remain in your computer's Git-ignored `.mlflow/`
directory; GPU jobs need only an HTTP connection to MLflow.

```mermaid
flowchart LR
    GPU[GPU server: runner and local results] -->|HTTP through SSH tunnel| ML[Your computer: MLflow]
    ML --> DB[SQLite file]
    ML --> Files[Artifact copies]
```

| Guide | Purpose |
| --- | --- |
| [Local server](local-server.md) | Start/stop MLflow and understand persistent storage |
| [Tracking configuration](configuration.md) | Dependency groups, CLI flags, and dry-run |
| [Server execution and SSH](server-execution.md) | Set up the tunnel, check an allocated node, submit jobs, and interpret the UI |
| [Recovery uploads](recovery.md) | Upload stored results after an interrupted connection |
| [Integration tests](integration-tests.md) | Verify HTTP tracking locally with fake adapters |

The [inference runner](../pipeline/results.md#optional-mlflow-tracking) documents
recorded fields and model-run lifecycle details. Tracking is optional and
disabled by default; its failures remain separate from inference failures.
