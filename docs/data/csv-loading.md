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

## Next steps

This is the file-reading layer, not conversion to `OriginalQuestion` or
`QuestionVariant`. The source CSV lacks question IDs and legend annotations;
these must come from data preparation. Schema constructors validate required
fields and Python types once records have been explicitly converted. The CSV
reader itself preserves raw values and does not call those constructors.
Schema conversion, source-category mapping, image-path handling and variant
linking remain separate tasks. The serialization of prepared schema fields
still needs to be agreed with the data preparation work.
