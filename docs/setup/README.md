# Setup and validation

For shared MLflow usage, choose [hosting and experiments](../components/mlflow/palladium-quickstart.md)
or [viewing results](../components/mlflow/server-execution.md).

Local preparation and server measurements are separate steps. Install Python
3.12 and uv, work from the repository root, and follow this order:

| Step | Guide | Needs model weights or a GPU? |
| --- | --- | --- |
| Install and run ordinary tests | [Local setup](local-setup.md) | No |
| Review pinned settings | [Model configuration](../components/models/configuration.md) | No |
| Validate input files and execution plan | [Pipeline CLI](../components/pipeline/cli.md#dry-run) | No |
| Prepare representative inputs and long answers | [Pilot preparation](../components/pipeline/pilot.md) | No |
| Verify real model loading and inference | [Server validation](server-validation.md) | **Yes** |
| Measure answer lengths and runtime | [Server pilot](server-validation.md#calibration-and-runtime-pilot) | **Yes** |
| Generate reports from saved measurements | [Pilot reporting](../components/pipeline/pilot.md#generate-the-report-locally) | No |
| Use the shared tracking server | [MLflow](../components/mlflow/README.md) | No for tracking itself |

## Validation status

The repository includes mocked adapter tests, fake-runner/pilot tests, and
opt-in integration tests with a temporary real MLflow server and fake adapters.
These verify implementation behavior; they do not establish real-model
compatibility, CUDA/driver compatibility, GPU memory use, image/tensor behavior,
answer completeness, or measured runtime. Successful GPU validation and final
calibration evidence have **not** been established by these local checks.

The checked-in `max_new_tokens=1024` remains **provisional**. Main execution is
blocked while `output_limit_provisional=true`. Confirm real server smoke runs,
both models' long-answer pilot results, manual completeness review, and runtime
estimates before changing that flag. A smoke run or fake result is not
calibration evidence.

See [server acceptance checks](server-validation.md#validation-record) for what
to record. Batch jobs compute the implemented metrics automatically after inference.
Manual adjudication and research statistics remain separate; inference
completion does not establish correctness.

The primary workflow runs directly with uv and Slurm. Existing
[container tooling](legacy-containers.md) is documented separately.
