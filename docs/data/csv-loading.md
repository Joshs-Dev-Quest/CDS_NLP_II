# Loading datasets and CSV files

## Loading a prepared dataset

The main pipeline calls this loader through `nlp_project.pipeline.run_pipeline`.
Run `python -m nlp_project` from the project directory to use the paths set in
`src/nlp_project/__main__.py`. That entry point loads and validates the data,
prints question and variant counts, and then finishes. To use different paths,
edit the entry point or call `run_pipeline` from your own Python script.
Data preparation, model inference and evaluation are separate.

Use `load_dataset` to read prepared original-question and variant CSV files,
convert their values, check IDs and references, group variants, and resolve
every original question's image path:

```python
from nlp_project.data.loader import load_dataset

dataset = load_dataset(
    questions_csv="data/processed/original_questions.csv",
    variants_csv="data/processed/question_variants.csv",
    image_dir="data/raw/images",
)

for question in dataset.questions:
    variants = dataset.variants_by_question[question.question_id]
    image_path = dataset.image_paths[question.question_id]
```

All three arguments accept strings or `Path` objects. Relative input paths are
resolved from the working directory. The CSV files must use the
[prepared record format](#converting-prepared-records), not raw MapVerse columns.

The returned `LoadedDataset` contains:

| Attribute | Contents |
| --- | --- |
| `questions` | Original question objects in CSV order, retaining their relative image paths. |
| `variants_by_question` | Question IDs mapped to lists of variants, preserving variant order within each group. |
| `image_paths` | Question IDs mapped to checked absolute image paths. Variants use their original's image. |

Questions without variants are retained and their images are still checked.
Header-only files are allowed for empty inputs. The image directory must exist
and be a directory, even when there are no questions. Loading does not modify
the CSV files or image files, decode images, or run model inference.

The loader stops on an error rather than returning a partially loaded dataset.
Schema conversion errors are reported as `ValueError` with the CSV path and
one-based **record number** (excluding the header, not a physical line number).
Other helpers retain their documented errors, including duplicate IDs, missing
references, malformed CSV and missing image files.

## Reading raw CSV records

The initial file reader uses the comma-separated CSV format supplied by
[MapVerse](https://github.com/CoRAL-ASU/MapVerse/blob/main/data/typed_questions.csv).
It accepts a local path and returns a list of dictionaries keyed by the header.
It does not download data.

```python
from nlp_project.data.loader import load_csv_records

records = load_csv_records("data/raw/typed_questions.csv")
```

The file must use UTF-8 (with or without a BOM), a header with non-empty,
unique column names, and the same number of columns in each record.
CSV quoting supports commas, escaped quotes and line breaks inside values.
A header-only file returns an empty list; blank data lines are skipped.

Record order, column names and cell contents are preserved. All values remain
strings: empty cells stay `""`, numeric answers stay text, and the source
`question_type` collection remains its original serialized string. No records
are selected, annotated, normalized or silently discarded as invalid.

Malformed CSV, ambiguous headers and mismatched row widths raise `ValueError`
with the source path and, for record errors, the physical line number.
Filesystem and decoding errors propagate to the caller.

## Converting prepared records

Prepared CSV files use the field names from the
[original question](original-question-schema.md) and
[variant](question-variant-schema.md) schemas as column names.

Original question columns (all required):

```text
question_id,map_id,image_path,map_type,question,reference_answer,answer_type,reasoning_classes,requires_legend
```

Variant columns (the last two may be omitted when not applicable):

```text
variant_id,original_question_id,question,reference_answer,perturbation_type,noise_operation,inverse_relation
```

| CSV field | Conversion |
| --- | --- |
| `image_path` | Non-empty string to `Path`, without filesystem access. |
| Category fields | Schema enum values, with surrounding whitespace removed. Spelling and case must match the enums. |
| `reasoning_classes` | Semicolon-separated labels, such as `Visual;Comparative`, to a `frozenset` of enums. Whitespace around labels is ignored; empty or unknown labels are rejected. |
| `requires_legend` | `true` or `false` to a Boolean, ignoring case and surrounding whitespace. Other values, including `0`, `1`, and blanks, are rejected. |
| `noise_operation`, `inverse_relation` | Enum values; absent or whitespace-only cells become `None`. Schema rules still require the applicable field for noise or inversion. |
| IDs, question and reference answer | Non-empty strings retained exactly, including numeric answers and surrounding whitespace. |

```python
from nlp_project.data.loader import (
    load_csv_records,
    parse_original_question,
    parse_question_variant,
)

questions = [
    parse_original_question(record)
    for record in load_csv_records("data/processed/original_questions.csv")
]
variants = [
    parse_question_variant(record)
    for record in load_csv_records("data/processed/question_variants.csv")
]
```

These functions convert one record at a time and run the schema's field checks.
Missing or blank required fields raise `ValueError`, non-string CSV values
raise `TypeError`, and invalid categories raise `ValueError`. The existing
schema rules also reject inappropriate or missing variant metadata. Extra
columns are ignored and input dictionaries are not modified.

This format is for prepared data. Raw MapVerse columns must be renamed and
annotated during data preparation; IDs, legend annotations and research labels
are not inferred. The source `question_type` list notation must be converted to
the semicolon-separated `reasoning_classes` format. `Positional` is not silently
mapped to `Spatial`.

## Categories and IDs

Prepared records must use the enums defined in the schemas. Constructing a
schema object with a raw string or a disallowed category raises `TypeError`;
converting an unknown string to an enum raises `ValueError`. No category aliases
are guessed, including the unresolved `Positional` to `Spatial` mapping.

After converting prepared records to schema objects, check their IDs:

```python
from nlp_project.data.validation import validate_unique_ids

validate_unique_ids(questions, variants)
```

Here `questions` and `variants` are lists of `OriginalQuestion` and
`QuestionVariant` objects. Duplicate `question_id` or `variant_id` values raise
`ValueError` naming the duplicate. The lists are checked separately, using
exact string comparisons. Shared map IDs and multiple variants referring to
the same original are allowed. The function does not modify the records.
Empty lists are allowed here; experiment-size checks are a separate task.

## Linking variants to originals

After parsing the records, group variants by their `original_question_id`:

```python
from nlp_project.data.loader import group_variants_by_question

variants_by_question = group_variants_by_question(questions, variants)

for question in questions:
    question_variants = variants_by_question[question.question_id]
```

The result is a dictionary from question ID to a list of `QuestionVariant`
objects. It contains every original question, including those without variants
(an empty list). Question order and variant order within each group are
preserved. Input records and lists are not modified.

The function first checks unique IDs with `validate_unique_ids`. Every variant
must then reference an existing original question, using an exact ID match.
A missing reference raises `ValueError` naming both the variant and the unknown
original ID. Questions sharing a map remain separate groups. Variants use the
image and metadata of the linked original; they have no separate image path.

Grouping allows incomplete samples and empty inputs. It does not check variant
counts, reference-answer agreement or the semantic quality of perturbations.
Those checks are separate from establishing the links.

## Image paths

Resolve each source `image_name` or prepared question's `image_path` against
the configured local image directory:

```python
from nlp_project.data.loader import resolve_image_path

image_dir = "data/raw/images"
image_paths = [
    resolve_image_path(record["image_name"], image_dir) for record in records
]
# For a prepared OriginalQuestion:
# image_path = resolve_image_path(question.image_path, image_dir)
```

Both arguments accept strings or `Path` objects. `image_dir` may be absolute or
relative to the working directory. Image paths must be relative to that directory;
subdirectories and filenames containing spaces are supported. The function
returns an absolute path with symlinks resolved, without changing the stored
relative path or any records. It does not search the working directory or other
fallback locations, expand `~` or environment variables, or download files.

The image directory must exist. Empty or whitespace-only image path strings,
absolute image paths, and paths that resolve outside the image directory raise
`ValueError`. This includes escapes through `..` or symlinks; symlinks whose
targets remain inside the resolved image directory are accepted. The configured
image directory may itself be a symlink.

Missing targets within the image directory (including broken symlinks) raise
`FileNotFoundError`. An
`image_dir` that is a file raises `NotADirectoryError`. Image paths pointing to
directories or other non-regular files raise `ValueError`; other filesystem
errors propagate. Checks cover file existence and type, not image decoding,
file extensions or image integrity. Tests create temporary placeholder files;
they require no downloaded map images.

## Scope

The individual helpers remain available for reading, conversion, grouping and
image-path resolution. `load_dataset` combines them for prepared input files.
Source annotation and category mapping belong to data preparation. The loader
does not enforce research sample sizes or verify reference-answer agreement
and the semantic quality of annotations.
