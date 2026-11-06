# Pipeline and results

The CLI validates inputs and configuration, converts the dataset into shared
requests, runs one or both adapters, and saves traceable local files. Optional
MLflow tracking uploads copies. The calibration tooling selects a pilot and
summarizes its saved measurements; scoring/statistics remain separate stages.

**Status:** pipeline, storage, tracking, pilot preparation and reporting are
implemented. Local tests use fake adapters. Actual GPU validation and measured
calibration remain pending.

## Reading order

| Question | Guide |
| --- | --- |
| Which CLI flags and execution modes are available? | [CLI and preflight](cli.md) |
| What are the files, row fields, counters and error states? | [Runner and output format](results.md) |
| How do I select long-answer cases and report timings? | [Calibration/runtime pilot](pilot.md) |
| How do I validate on the actual server? | [Server procedure](../../setup/server-validation.md) |
| How does tracking mirror local files and recover? | [MLflow](../mlflow/00-mlflow.md) |

```mermaid
flowchart LR
    CSV[Prepared CSVs and image paths] --> V[Preflight]
    Config[Model configuration] --> V
    V --> Dry[Dry-run JSON plan]
    V --> Runner[Sequential model runner]
    Runner --> Files[Local configuration, metadata and JSONL]
    Files --> Report[Pilot report and manual long-answer review]
    Files --> ML[Optional MLflow copies]
```

`run_pipeline(...)` remains the data-loader API. `run_experiment(...)` is the
validated inference entry point. Smoke runs one original; pilot runs all
supplied sample inputs; main enforces the prescribed structural sample and
requires a calibrated limit. Dry-run validates locally without loading weights.
