# Calibration and runtime pilot

The pilot prepares evidence for MOD-04 (complete long answers under the output
limit) and MOD-07 (runtime estimation). Preparation and reporting run locally
using the standard library. Actual measurements must be collected later on the
GPU server. The tool never manufactures research samples or automatically
changes the provisional limit in `configs/models.toml`.

## Prepare real inputs locally

Use your prepared candidate pool with real map paths and reference answers:

```bash
uv run --locked python scripts/pilot.py prepare \
  --questions-csv data/processed/original_questions.csv \
  --variants-csv data/processed/question_variants.csv \
  --image-dir data/raw/images \
  --config configs/models.toml --output-dir pilots/calibration-001
```

The supplied pool must contain all three map types and both Listing and Ranking
answers. Selection is deterministic: it first includes the longest listing and
ranking references by character count, then fills per-map quotas and greedily
covers available map/answer/perturbation combinations, reasoning labels, and
legend annotations. Ties use question IDs; original source order is retained
for execution. All variants belonging to selected originals are preserved.

Defaults are at most **18 originals**, aiming for **3 per map type**. Adjust
`--max-originals` and `--per-map-type` for the available runtime. Selection can
finish below the maximum once available features are covered. Missing source
reasoning classes and uncovered selected features are recorded, not silently
treated as representative. Insufficient quotas/limits and absent long answer
types fail before preparation writes files.

Character count is a proxy for selecting potentially long answers, not a token
count or a count of list items. Inspect the supplied MapVerse pool and add known
worst cases explicitly, repeating the flag as needed:

```text
--long-question-id YOUR_LONG_LIST_ID --long-question-id YOUR_LONG_RANKING_ID
```

These IDs must identify Listing/Ranking originals. Verify that candidates cover
the longest observed MapVerse lists/rankings, unusual map image sizes and
layouts, and intended reasoning cases. The tool can only inspect the supplied
pool and annotations; it cannot certify corpus-wide worst cases or human
review approvals. Keep pilot inputs separate from final experiment results.

The new directory contains `questions.csv`, `variants.csv`, a copied
`models.toml`, and `plan.json`. The plan records selected IDs, long cases,
coverage gaps, reference character lengths, file checksums, and the full
candidate pool's runtime strata/counts. It does not copy images. Existing
destination directories are rejected.

## Validate without weights

```bash
uv run --locked python scripts/pilot.py run \
  --pilot-dir pilots/calibration-001 --dry-run
```

This verifies prepared-file checksums and invokes the pipeline's normal
pilot preflight without constructing adapters, contacting MLflow, loading
weights, writing result files, or initializing CUDA. If paths change when the
pilot is transferred to the server, override `--image-dir`.

## Measure later on the GPU server

Inside an appropriate GPU allocation, run both adapters sequentially on the
same prepared inputs:

```bash
srun uv run --locked --group inference python scripts/pilot.py run \
  --pilot-dir pilots/calibration-001 --image-dir /persistent/maps/images \
  --output-dir runs/calibration-001 --run-inference
```

Weight loading requires explicit `--run-inference`. Without it, only
`--dry-run` is accepted. `--models qwen` or `--models internvl` can troubleshoot
one adapter, but a complete calibration report needs both models. The run uses
the prepared generation/runtime settings and still treats its output limit as
provisional. Exit codes follow the pipeline: 0 for complete inference, 1 for
missing/failed answers, and 2 for invalid arguments/preflight.

To use the tracked [batch script](../mlflow/palladium-quickstart.md), supply the
prepared files instead:

```bash
sbatch scripts/run_experiment.sh \
  --questions-csv pilots/calibration-001/questions.csv \
  --variants-csv pilots/calibration-001/variants.csv \
  --config pilots/calibration-001/models.toml \
  --image-dir /persistent/maps/images --output-dir runs/calibration-001
```

## Generate the report locally

Copy the complete result directory back, or report on the server:

```bash
uv run --locked python scripts/pilot.py report \
  --pilot-dir pilots/calibration-001 --run-dir runs/calibration-001 \
  --output-dir reports/calibration-001
```

Reporting reads saved files only and does not require original images, a GPU,
inference dependencies, or MLflow connectivity. The report includes per-model
loading/runtime observations, mean/median/interpolated P95/max row times,
generated-token distributions, errors, missing/unrecorded answers, cap hits,
unknown token observations, provenance, and input coverage. Invalid timings,
duplicate/unknown rows, changed prepared configuration, and mismatched input
text or identities are rejected.

Runtime projection uses **one measured load time plus the sum of each target
stratum's input count multiplied by its successful pilot mean**. Strata are
map type × answer type × original/perturbation condition. It targets the full
supplied candidate pool; it is a main-experiment projection only when that pool
is the structurally complete final dataset. Missing strata, incomplete runs,
missing/failed outputs, unknown cap observations, or capped outputs suppress
the affected model's projection. The sequential total is available only when
both models have projections.

P95 is descriptive, not a confidence interval. Warm-up, variation between maps,
disk I/O, GPU load, cleanup, scheduling and tracking overhead affect wall time.
Pilot row times include first-call warm-up; they are not pure CUDA kernel
benchmarks. Keep the server/runtime configuration unchanged when interpreting
the projection and allow operational headroom when requesting Slurm time.

Outputs are `report.json`, `report.md`, and `long-answer-review.csv`. Review
every marked long-case original and its variants for both models against the
map and expected complete list/ranking. Mark `complete` as `true` or `false`;
blank entries remain pending. This is completeness review, not automatic
scientific correctness scoring. Reviews are bound to the saved raw answer;
stale approvals for different outputs are rejected. Regenerate into a new directory:

```bash
uv run --locked python scripts/pilot.py report \
  --pilot-dir pilots/calibration-001 --run-dir runs/calibration-001 \
  --review-csv reports/calibration-001/long-answer-review.csv \
  --output-dir reports/calibration-001-reviewed
```

A cap hit requests a higher-limit rerun; unknown tokens, missing rows, and
errors remain incomplete evidence. An explicitly incomplete long answer blocks
readiness even if it did not hit the cap. The candidate limit is rounded to a
64-token boundary using a configurable `--safety-factor` (default 1.25), never
below the tested limit, and at least twice the tested limit after a cap hit.
If the margin suggests a larger limit even without a hit, the report marks
`needs_margin_rerun` and withholds readiness until it is retested.
This is a heuristic suggestion, not a measured guarantee. If you change the
limit, prepare and execute a new pilot with that configuration and recheck long
answers before using it for the main experiment.

Readiness requires both models' complete, uncapped results, explicit long-case
approvals, and no recorded coverage gaps. It is a recommendation for manual
configuration review. The tool never clears `output_limit_provisional`; update
the shared main configuration yourself only after the actual server evidence
and manual checks justify it. Preserve each tested configuration and report.

## Local verification

`tests/test_pilot.py` uses temporary synthetic records, fake adapters and fake
timings. It checks selection, long-case inclusion, CSV round trips, stratified
projection math, P95 aggregation, incomplete/capped results, manual review,
tampered inputs, and guarded dry runs. Synthetic fixtures are test data only;
their timings are not model measurements. No test loads a model or uses a GPU.
