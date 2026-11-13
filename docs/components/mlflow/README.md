# MLflow

The experiment runner saves results on the GPU server. In the
[Palladium setup](palladium-quickstart.md), MLflow also runs on Palladium and
stores tracking records and artifact copies at the separately configured
`mlflow.database` and `mlflow.artifacts` paths. Your laptop accesses its UI
through `make mlflow-tunnel`. The browser tunnel is independent
of server-side experiment logging.

```mermaid
flowchart LR
    GPU[Palladium: runner and local results] -->|HTTP on port 5000| ML[Palladium: MLflow]
    Laptop[Laptop browser on port 5050] -->|SSH local forwarding| ML
    ML --> DB[SQLite file]
    ML --> Files[Artifact copies]
```

| Guide | Purpose |
| --- | --- |
| [Palladium quick start](palladium-quickstart.md) | Start MLflow on the server, open the laptop tunnel, submit the Slurm check |
| [Local server](local-server.md) | Start/stop MLflow and understand persistent storage |
| [Tracking configuration](configuration.md) | Dependency groups, CLI flags, and dry-run |
| [Alternative laptop hosting](server-execution.md) | Run MLflow on your laptop using a reverse tunnel, plus detailed job/UI guidance |
| [Recovery uploads](recovery.md) | Upload stored results after an interrupted connection |
| [Integration tests](integration-tests.md) | Verify HTTP tracking locally with fake adapters |

The [inference runner](../pipeline/results.md#optional-mlflow-tracking) documents
recorded fields and model-run lifecycle details. Tracking is optional and
disabled by default; its failures remain separate from inference failures.
