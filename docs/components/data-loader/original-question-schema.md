# Original question schema

`nlp_project.data.schema.OriginalQuestion` defines one prepared original
question for the research sample. It is an immutable, keyword-only Python
dataclass using the standard library. All fields are required and validated
when an instance is constructed.

| Field | Python type | Meaning |
| --- | --- | --- |
| `question_id` | `str` | Stable, unique question identifier assigned during preparation and traceable to the source record. |
| `map_id` | `str` | Stable map identifier shared by all questions referring to the same map; used for statistical clustering. |
| `image_path` | `Path` | Image file path relative to the configured image directory. |
| `map_type` | `MapType` | `Choropleth`, `Network`, or `Marker`. |
| `question` | `str` | Original question text, without perturbation. |
| `reference_answer` | `str` | Reference answer as supplied, before parsing or normalization. |
| `answer_type` | `AnswerType` | `Boolean`, `Single Entity`, `Counting`, `Listing`, `Ranking`, or `Reasoning`. |
| `reasoning_classes` | `frozenset[ReasoningClass]` | One or more of `Visual`, `Spatial`, and `Comparative`; multiple labels are preserved. |
| `requires_legend` | `bool` | Manual annotation: `True` requires the legend, `False` does not. Missing annotation must not default to `False`. |

Reference answers remain text so that parsing does not discard list elements,
ranking order, or ties. `answer_type` preserves the source category for later
format-specific evaluation. `Reasoning` answers may require manual evaluation.

## Relationship to MapVerse

The upstream [question CSV](https://github.com/CoRAL-ASU/MapVerse/blob/main/data/typed_questions.csv)
contains `image_name`, `question`, `correct_answer`, `question_type`,
`answer_type`, `map_type`, `image_size_bucket`, and `geographic_level`.
This internal schema describes prepared records, not the raw CSV layout.

- `question` and `answer_type` correspond to the source fields of the same name;
  `reference_answer` corresponds to `correct_answer`.
- `image_path` identifies the image supplied by `image_name`.
- Source map categories such as `_choropleth` must be converted to the internal
  research categories during preparation or import.
- The source CSV has no explicit question ID or legend annotation. Data
  preparation must provide stable IDs, preserve their source mapping, and
  annotate legend use.
- The source uses `Positional`, while the research requirements use `Spatial`.
  Their mapping must be agreed during data preparation; this schema does not
  silently equate them. The exclusion policy for mixed `Other` labels also
  remains to be decided.

## Scope

`__post_init__` checks the required Python types, non-empty identifiers,
questions and reference answers, a non-empty `frozenset` of reasoning enums,
and an explicit Boolean legend annotation. Incorrect types raise `TypeError`;
empty or whitespace-only required text and empty reasoning sets raise
`ValueError`. Errors name the affected field. Omitted fields raise the standard
dataclass `TypeError`.

Values are never coerced or normalized: `"false"`, `0` and `1` are not accepted
as booleans, and a counting answer must remain a string. Enum instances and
`Path` objects must be supplied explicitly. Valid text retains its whitespace.

The [CSV reader](csv-loading.md) still loads source records as strings.
`parse_original_question` converts a prepared CSV record to this schema using
the [documented field format](csv-loading.md#converting-prepared-records). The
`validate_unique_ids` function checks question and variant ID uniqueness across
prepared records. `resolve_image_path` in the loader resolves `image_path` against
the configured image directory and checks that it points to an existing regular
file within that directory (see [image paths](csv-loading.md#image-paths)).
`load_dataset` calls this for every question and returns the absolute paths
separately from the original records. Schema construction itself does not access
the filesystem.
Preparation of raw MapVerse records and answer parsing remain separate tasks.

Perturbed questions use the separate [variant schema](question-variant-schema.md)
and refer to their original through `original_question_id`.

Requirements: [DAT-01 to DAT-04 and answer processing](../../requirements/map-vqa-anforderungen.md).
