# Reading CSV files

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

## Next steps

This is the file-reading layer, not conversion to `OriginalQuestion` or
`QuestionVariant`. The source CSV lacks question IDs and legend annotations;
these must come from data preparation. Schema constructors validate required
fields and Python types once records have been explicitly converted. The CSV
reader itself preserves raw values and does not call those constructors.
Schema conversion, source-category mapping and variant linking remain separate
tasks. The serialization of prepared schema fields still needs to be agreed
with the data preparation work.
