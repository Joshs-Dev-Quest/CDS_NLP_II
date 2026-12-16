# Import resolved review exports

`resolved_questions.csv` combines reviewed variants with original-question
metadata. It is not directly the two-file inference format. The import script
joins stable IDs to `data/original_questions.csv` (answer type) and
`data/variant_questions.csv` (noise operation/inversion relation).

From the server repository root:

```bash
make convert-data
```

Inputs stay in the shared Scratch directory. Output defaults to the repository
so conversion does not require write permission in the shared transfer directory.
The central workflow TOML defines paths; existing Make variables remain overrides:

| Variable | Default |
| --- | --- |
| `REVIEW_CSV` | `$(HOME)/../../scratch/NLP-MapVerse/transfer/resolved_questions.csv` |
| `REVIEW_IMAGE_DIR` | `$(HOME)/../../scratch/NLP-MapVerse/data/imgs` |
| `REVIEW_OUTPUT_DIR` | `data/processed/prepared-test` |
| `REVIEW_ORIGINALS_CSV` | `data/original_questions.csv` |
| `REVIEW_VARIANTS_CSV` | `data/variant_questions.csv` |

Run `make config-init`, then edit `paths.review_csv`, `paths.images`,
`paths.prepared_data`, `paths.originals_csv`, and `paths.variants_csv` in
`configs/workflow.toml`. Use `CONFIG=...` to choose another file. Paths can also be
overridden for a single invocation, for example
`make convert-data REVIEW_OUTPUT_DIR=/path/to/new-output`.

By default **all supplied rows are retained**, regardless of review flags.
Original questions are deduplicated by `original_question_id`; every variant
remains a row. There is no required research sample size for this conversion.

Original/variant texts, reference answers, and annotations come from the supplied
export. Missing `answer_type`, `noise_operation`, and `inverse_relation` come
from the source metadata files above; use `--originals-csv` and `--variants-csv`
to select other paths. Legend values `0/1` are converted to `false/true`.
Unknown source IDs, conflicting repeated original metadata, invalid field values
and missing image paths are reported. Source files remain unchanged.
The source variant-metadata CSV may omit unused trailing annotations such as
`source_word_index`, `character_index`, and `original_word`. Required lookup
metadata must still be present; extra cells and malformed headers are rejected.
The reviewed input and generated pipeline CSVs retain strict CSV validation.

The new directory contains `original_questions.csv`, `question_variants.csv`
and `import-report.json`. Its `input_variant_count` and `variant_count` show
whether every supplied variant was retained. `approved_variant_count` is
informational, not a default filter. The output directory must not already exist.

Filtering is optional: `--approved-only` keeps only rows with both
`pipeline_ready=true` and `final_label=true`. `--exclude-originals-csv PATH`
explicitly excludes listed original IDs. Neither option is applied by default.

Validate without loading weights:

```bash
uv run --locked python -m nlp_project --mode pilot --dry-run \
  --questions-csv data/processed/prepared-test/original_questions.csv \
  --variants-csv data/processed/prepared-test/question_variants.csv \
  --image-dir ~/../../scratch/NLP-MapVerse/data/imgs
```

For the test, submit a tracked pilot:

```bash
make sbatch-experiment
```

The target uses the same configured prepared-data and image paths as conversion,
both models, and `experiment.mode` (default `pilot`). The experiment name comes
from `mlflow.experiment` (default `map-vqa`) and the job endpoint from
`mlflow.job_tracking_uri`. Output goes to `paths.runs/<mode>-<job-id>/`.
`EXPERIMENT_NAME`, `EXPERIMENT_MODE`, and tracking environment variables remain
overrides; see [configuration priorities](../../setup/workflow-configuration.md).
The target submits a job;
it does not rerun conversion or start the tracking server.

MLflow must be running and reachable from the allocated node. Pilot mode runs
all supplied inputs; it does not automatically subsample or certify calibration.
Use `EXPERIMENT_MODE=smoke` before `sbatch` for one original per model first.

`tests/test_review_import.py` checks retention of all rows, optional approvals/exclusions, restored operation
metadata, preserved export texts, normalized annotations and CSV round trips
using temporary data. Importing performs no model loading or image decoding.
