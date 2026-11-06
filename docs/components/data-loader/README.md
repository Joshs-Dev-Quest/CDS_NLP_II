# Data Loader

The Data Loader reads the prepared CSV files produced during data preparation,
validates them against the [schemas](#concept-map-reading-order), links every variant to its
original question, and resolves the image path of every original question. It
is the first stage of the Python pipeline and the only module that reads
`data/processed/*.csv`.

**Status:** implemented · **Source:** `src/nlp_project/data/` ·
**Entry point:** `nlp_project.pipeline.run_pipeline`

## In the pipeline

```mermaid
flowchart LR
    A[(original_questions.csv)] --> L
    B[(question_variants.csv)] --> L
    C[image directory] --> L
    L["Data Loader"] --> D["LoadedDataset<br/><small>in memory</small>"]
    D --> I["Model Inference"]

    classDef store fill:#2e6295,stroke:#1d4060,color:#fff
    classDef container fill:#438dd5,stroke:#2e6295,color:#fff
    class A,B,C store
    class L,I container
```

- **Input:** two prepared CSV files and the image directory on disk.
- **Output:** an in-memory `LoadedDataset` with `questions`,
  `variants_by_question`, and `image_paths`.
- **No file is written, no image is decoded, no model is called.** All of
  those belong to downstream components.

## Where to find what

The documentation is split into three pages:

- **[Loading datasets](csv-loading.md)** — *how* to call the loader, the CSV
  format, error behaviour, and image-path rules.
- **[Original question schema](original-question-schema.md)** — *what* an
  original question consists of: its fields, types, and relationship to
  MapVerse.
- **[Question variant schema](question-variant-schema.md)** — *what* a variant
  consists of: its fields, per-perturbation conditions, and validation
  contract.

| I want to know… | Page | Section |
| --- | --- | --- |
| How do I load a dataset in code? | [Loading datasets](csv-loading.md) | [Loading a prepared dataset](csv-loading.md#loading-a-prepared-dataset) |
| What does `load_dataset` return? | [Loading datasets](csv-loading.md) | [Loading a prepared dataset](csv-loading.md#loading-a-prepared-dataset) |
| Which columns must my CSV have? | [Loading datasets](csv-loading.md) | [Converting prepared records](csv-loading.md#converting-prepared-records) |
| How is a CSV cell interpreted (bool, enum, `frozenset`)? | [Loading datasets](csv-loading.md) | [Converting prepared records](csv-loading.md#converting-prepared-records) |
| How do I read raw MapVerse records? | [Loading datasets](csv-loading.md) | [Reading raw CSV records](csv-loading.md#reading-raw-csv-records) |
| How are variants linked to their originals? | [Loading datasets](csv-loading.md) | [Linking variants to originals](csv-loading.md#linking-variants-to-originals) |
| How are image paths resolved? | [Loading datasets](csv-loading.md) | [Image paths](csv-loading.md#image-paths) |
| What errors can occur, and when? | [Loading datasets](csv-loading.md) | *distributed across sections* |
| What fields does an `OriginalQuestion` have? | [Original question schema](original-question-schema.md) | *fields table* |
| Why is `requires_legend` a `bool`, not a string? | [Original question schema](original-question-schema.md) | *fields table* |
| How does an `OriginalQuestion` map to MapVerse columns? | [Original question schema](original-question-schema.md) | [Relationship to MapVerse](original-question-schema.md#relationship-to-mapverse) |
| What fields does a `QuestionVariant` have? | [Question variant schema](question-variant-schema.md) | *fields table* |
| Which fields are required per perturbation type? | [Question variant schema](question-variant-schema.md) | [Conditions](question-variant-schema.md#conditions) |
| How does an inverse relation work? | [Question variant schema](question-variant-schema.md) | [Conditions](question-variant-schema.md#conditions) |
| What does the loader *not* do? | [Loading datasets](csv-loading.md) | [Scope](csv-loading.md#scope) |

## Concept map — reading order

1. **[Loading datasets](csv-loading.md)** — the whole story: what the loader
   reads, what it returns, what it rejects. Start here unless you are writing
   a CSV.
2. **[Original question schema](original-question-schema.md)** — read when you
   write or review an `original_questions.csv`.
3. **[Question variant schema](question-variant-schema.md)** — read when you
   write or review a `question_variants.csv`, or when you design the variant
   generator.

## Quick start

```python
from nlp_project.pipeline import run_pipeline

dataset = run_pipeline(
    questions_csv="data/processed/original_questions.csv",
    variants_csv="data/processed/question_variants.csv",
    image_dir="data/raw/images",
)
variant_count = sum(len(v) for v in dataset.variants_by_question.values())
print(f"{len(dataset.questions)} originals, {variant_count} variants")
```

For the low-level functions, the CSV format, and error semantics, see
[Loading datasets](csv-loading.md).

## Requirements coverage

The Data Loader **structurally supports** the requirements below. It does not
**enforce** research completeness at load time. Main-mode pipeline preflight
checks sample sizes and variant counts; annotation quality and human approval
remain external data-preparation responsibilities.
See the linked requirements pages for the full acceptance criteria.

| Requirement | Structurally supported because… | Enforced at load time? |
| --- | --- | --- |
| [DAT-01](../../requirements/map-vqa-anforderungen.md#2-datengrundlage) — 150 questions, 50/50/50 | The loader loads whatever the CSV contains, including 150 rows | No — checked by main-mode preflight |
| [DAT-02](../../requirements/map-vqa-anforderungen.md#2-datengrundlage) — reasoning classes | `reasoning_classes: frozenset[ReasoningClass]` on every original | Only Visual, Spatial and Comparative enum values are accepted; Other is rejected |
| [DAT-03](../../requirements/map-vqa-anforderungen.md#2-datengrundlage) — legend annotation | `requires_legend: bool`, required, no default | Boolean is required; annotation quality is not |
| [DAT-04](../../requirements/map-vqa-anforderungen.md#2-datengrundlage) — map and question IDs | `question_id`, `map_id`, both required non-empty | Uniqueness within one CSV only; traceability to MapVerse is not checked |
| [PER-01](../../requirements/map-vqa-anforderungen.md#3-sprachliche-perturbationen-und-qualitatsprufung) — unchanged map | Variants have no `image_path`; they inherit the original's | Yes — a per-variant image cannot be expressed |
| [PER-02 – PER-06](../../requirements/map-vqa-anforderungen.md#3-sprachliche-perturbationen-und-qualitatsprufung) — perturbation quality | `PerturbationType`, `NoiseOperation`, `InverseRelation` enums | Enum validity only; semantic quality is not checked |
| [PER-07](../../requirements/map-vqa-anforderungen.md#3-sprachliche-perturbationen-und-qualitatsprufung) — two independent reviewers | Not representable in the schema | No — separate review process |
| [PER-08](../../requirements/map-vqa-anforderungen.md#3-sprachliche-perturbationen-und-qualitatsprufung) — variant ↔ original | `original_question_id` required on every variant | Yes — the link is checked at load time |
| [ANT-01](../../requirements/map-vqa-anforderungen.md#5-antwortverarbeitung-und-vergleich) — normalization | Not done here | No — belongs to Scoring |

## Scope boundaries

The Data Loader is intentionally small. It does **not**:

- select questions from MapVerse — see [Question Selection](../../requirements/map-vqa-anforderungen.md#2-datengrundlage);
- generate paraphrases, noise, or inversions — see [Variant Generation](../../requirements/map-vqa-anforderungen.md#3-sprachliche-perturbationen-und-qualitatsprufung);
- check whether variants have passed human review — see [Variant Validation](../../requirements/map-vqa-anforderungen.md#3-sprachliche-perturbationen-und-qualitatsprufung);
- normalize or match answers — see [Scoring](../../requirements/map-vqa-anforderungen.md#5-antwortverarbeitung-und-vergleich);
- run models — see [Model Inference](../models/00-models.md);
- enforce experiment sizes or annotation quality — that is the job of data
  preparation and main-mode preflight.

## Open decisions affecting this component

None at present. The loader follows the schemas exactly and makes no research
decisions of its own. If a research decision changes a field type or a required
column, the schema pages must be updated first, then the loader.

The open decisions that affect the *data* this loader consumes are listed in
the requirements pages:

- Handling of mixed `Other` labels — [Datenauswahl](../../requirements/map-vqa-anforderungen.md#9-offene-festlegungen-vor-der-durchfuhrung)
- Concrete positions for character noise — [Perturbationen](../../requirements/map-vqa-anforderungen.md#9-offene-festlegungen-vor-der-durchfuhrung)
- Storage layout for sample and variants — [Abnahme & offene Punkte](../../requirements/map-vqa-anforderungen.md#8-abnahme-und-ergebnisumfang)

## Related components

- **Upstream:** [Question Selection](../../requirements/map-vqa-anforderungen.md#2-datengrundlage),
  [Variant Generation](../../requirements/map-vqa-anforderungen.md#3-sprachliche-perturbationen-und-qualitatsprufung),
  [Variant Validation](../../requirements/map-vqa-anforderungen.md#3-sprachliche-perturbationen-und-qualitatsprufung) — produce the CSV files the
  loader reads.
- **Downstream:** [Model Inference](../models/00-models.md) — consumes the
  `LoadedDataset`.