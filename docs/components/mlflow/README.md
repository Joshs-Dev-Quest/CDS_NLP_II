# Shared MLflow workflow

MLflow runs centrally on Palladium. The hosting account owns the database and
artifact files; everyone else uses the HTTP API and UI through SSH. Clients
need no access to Scratch. The two operating guides are:

| Workflow | Who uses it | Guide |
| --- | --- | --- |
| Hosting and experiments | Account with writable server storage and Slurm access | [Start, check, submit and recover](palladium-quickstart.md) |
| View results | People with access to the hosted service, including accounts without Scratch write access | [Browse, compare and optionally reevaluate](server-execution.md) |

```mermaid
flowchart LR
    Job[Slurm: inference and evaluation] -->|job_tracking_uri| ML[Central MLflow]
    Reader[Browser and local evaluation cache] -->|tracking_uri via SSH| ML
    ML --> DB[Database on SQLite-compatible storage]
    ML --> Files[Artifacts on Scratch]
```

The standard batch command automatically evaluates and publishes. Inference,
evaluation and upload status remain separate; a failed stage cannot appear as a
fully successful workflow. Frozen input artifacts make reevaluation independent
of changes to the original CSVs. Reevaluation by Run ID only publishes reports
and evaluation metrics to the existing runs.

Reference pages: [configuration](../../setup/workflow-configuration.md),
[storage, restart and backup](local-server.md), [recovery](recovery.md),
[low-level tracking API](configuration.md), [integration tests](integration-tests.md),
and [Palladium acceptance](palladium-validation.md).
