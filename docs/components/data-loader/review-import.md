# Import resolved review exports

`resolved_questions.csv` combines reviewed variants with original-question
metadata. It is not directly the two-file inference format. The import script
joins stable IDs to `data/original_questions.csv` (answer type) and
`data/variant_questions.csv` (noise operation/inversion relation).

From the server repository root:

```bash
uv run --locked python scripts/import_reviewed.py \
  --resolved-csv ~/../../scratch/NLP-MapVerse/transfer/resolved_questions.csv \
  --image-dir ~/../../scratch/NLP-MapVerse/data/imgs \
  --output-dir ~/../../scratch/NLP-MapVerse/transfer/prepared-test
```

By default **all supplied rows are retained**, regardless of review flags.
Original questions are deduplicated by `original_question_id`; every variant
remains a row. There is no required research sample size for this conversion.

Original/variant texts, reference answers, and annotations come from the supplied
export. Missing `answer_type`, `noise_operation`, and `inverse_relation` come
from the source metadata files above; use `--originals-csv` and `--variants-csv`
to select other paths. Legend values `0/1` are converted to `false/true`.
Unknown source IDs, conflicting repeated original metadata, invalid field values
and missing image paths are reported. Source files remain unchanged.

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
  --questions-csv ~/../../scratch/NLP-MapVerse/transfer/prepared-test/original_questions.csv \
  --variants-csv ~/../../scratch/NLP-MapVerse/transfer/prepared-test/question_variants.csv \
  --image-dir ~/../../scratch/NLP-MapVerse/data/imgs
```

For the test, submit a tracked pilot:

```bash
sbatch scripts/run_experiment.sh \
  --questions-csv ~/../../scratch/NLP-MapVerse/transfer/prepared-test/original_questions.csv \
  --variants-csv ~/../../scratch/NLP-MapVerse/transfer/prepared-test/question_variants.csv \
  --image-dir ~/../../scratch/NLP-MapVerse/data/imgs \
  --tracking-uri http://127.0.0.1:5000 --experiment-name map-vqa-reviewed
```

MLflow must be running and reachable from the allocated node. Pilot mode runs
all supplied inputs; it does not automatically subsample or certify calibration.
Use `EXPERIMENT_MODE=smoke` before `sbatch` for one original per model first.

`tests/test_review_import.py` checks retention of all rows, optional approvals/exclusions, restored operation
metadata, preserved export texts, normalized annotations and CSV round trips
using temporary data. Importing performs no model loading or image decoding.
