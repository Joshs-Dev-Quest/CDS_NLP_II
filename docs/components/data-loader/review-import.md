# Import resolved review exports

`resolved_questions.csv` combines reviewed variants with original-question
metadata. It is not directly the two-file inference format. The import script
joins stable IDs to `data/original_questions.csv` (answer type) and
`data/variant_questions.csv` (noise operation/inversion relation).

From the server repository root:

```bash
uv run --locked python scripts/import_reviewed.py \
  --resolved-csv ~/../../scratch/NLP-MapVerse/transfer/resolved_questions.csv \
  --exclude-originals-csv ~/../../scratch/NLP-MapVerse/transfer/original_questions_to_fix.csv \
  --image-dir ~/../../scratch/NLP-MapVerse/data/imgs \
  --output-dir data/processed/reviewed-20261112
```

Only rows with both `pipeline_ready=true` and `final_label=true` are included
(case-insensitive true/false and 1/0 are accepted). The optional exclusion file
removes all variants belonging to listed `original_question_id` values. This
keeps known problematic originals out until their source/export is reconciled.
The importer trusts exported review decisions; it does not perform reviews.

Reviewed question/reference text and reviewed reasoning/legend annotations are
preserved. Legend values are converted to `true`/`false`; original/source text,
map metadata, variant identity/type, schema validity and image paths are checked.
Unknown IDs or conflicting metadata fail before output is written. The tool
does not guess missing types or operations. Source files remain unchanged.

The new directory contains `original_questions.csv`, `question_variants.csv`
and `import-report.json` with included/skipped counts and source paths. Originals
with no retained approved variants are omitted. Existing destinations are
rejected. This is a reviewed subset, not automatically the full main dataset.

Validate without loading weights:

```bash
uv run --locked python -m nlp_project --mode pilot --dry-run \
  --questions-csv data/processed/reviewed-20261112/original_questions.csv \
  --variants-csv data/processed/reviewed-20261112/question_variants.csv \
  --image-dir ~/../../scratch/NLP-MapVerse/data/imgs
```

After reviewing the counts, submit a tracked pilot:

```bash
sbatch scripts/run_experiment.sh \
  --questions-csv data/processed/reviewed-20261112/original_questions.csv \
  --variants-csv data/processed/reviewed-20261112/question_variants.csv \
  --image-dir ~/../../scratch/NLP-MapVerse/data/imgs \
  --tracking-uri http://127.0.0.1:5000 --experiment-name map-vqa-reviewed
```

MLflow must be running and reachable from the allocated node. Pilot mode runs
all supplied inputs; it does not automatically subsample or certify calibration.
Use `EXPERIMENT_MODE=smoke` before `sbatch` for one original per model first.
Main requires a complete dataset and a calibrated limit; do not clear the
provisional flag simply to bypass its checks.

`tests/test_review_import.py` checks approvals, exclusions, restored operation
metadata, changed source identities, normalized annotations and CSV round trips
using temporary data. Importing performs no model loading or image decoding.
