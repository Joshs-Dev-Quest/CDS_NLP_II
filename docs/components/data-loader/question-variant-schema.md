# Question variant schema

`nlp_project.data.schema.QuestionVariant` describes one prepared linguistic
variant of an [original question](original-question-schema.md). It is an
immutable, keyword-only dataclass using the standard library, with field
validation on construction.

| Field | Python type | Meaning |
| --- | --- | --- |
| `variant_id` | `str` | Stable, unique identifier for this variant. |
| `original_question_id` | `str` | The `question_id` of the original question. |
| `question` | `str` | Perturbed question text. |
| `reference_answer` | `str` | Expected answer as unparsed text, fixed during preparation. |
| `perturbation_type` | `PerturbationType` | `paraphrase`, `character_noise`, or `inverse_relation`. |
| `noise_operation` | `NoiseOperation \| None` | `deletion`, `duplication`, or `transposition` for character noise; otherwise `None`. Defaults to `None`. |
| `inverse_relation` | `InverseRelation \| None` | `north_south`, `east_west`, `above_below`, or `left_right` for inversion; otherwise `None`. Defaults to `None`. |

The first five fields are required. The original question supplies the image,
map ID, map type, answer type, reasoning classes and legend annotation. These
values are not duplicated in variants: all variants use the original's
unchanged map and remain associated with that original for evaluation.

## Conditions

| Perturbation | Reference answer | Noise operation | Inverse relation |
| --- | --- | --- | --- |
| Paraphrase | Same as the original | `None` | `None` |
| Character noise | Same as the original | Required | `None` |
| Inverse relation | Expected answer after swapping the reference objects | `None` | Required |

An inverse relation specifies a bidirectional transformation. For example,
`north_south` means North becomes South and South becomes North. This rule is
separate from the reference answer: the evaluator must distinguish a consistent
answer transformation from the correctness of both answers.

Example: if the original asks where A is relative to B and the answer is
North, the inverse variant asks where B is relative to A, has reference answer
South, and uses `InverseRelation.NORTH_SOUTH`.

## Scope and validation contract

Construction requires non-empty string IDs, question and reference answer,
a `PerturbationType` enum, and the condition-specific enum fields shown above.
Omitted or incorrectly typed required fields raise `TypeError`. Empty or
whitespace-only text and metadata belonging to another perturbation type raise
`ValueError`. Errors identify the affected field; values are not coerced.

`validate_unique_ids` checks variant ID uniqueness across prepared records.
`group_variants_by_question` checks that each original question exists and
groups its variants by ID (see [linking](csv-loading.md#linking-variants-to-originals)).
Main-mode pipeline preflight checks that paraphrase and noise reference answers
match the original. Construction and ordinary loading do not perform that
comparison; construction itself does not look up the original question.

The full experiment requires three paraphrases and three noise variants per
original (one per noise operation), plus one inversion per eligible original.
These are dataset-level checks, not responsibilities of a single variant.

The [CSV reader](csv-loading.md) reads files without schema conversion.
`parse_question_variant` converts prepared records using the
[documented field format](csv-loading.md#converting-prepared-records).
Variant generation, edit-position provenance, independent review records,
cross-record validation and evaluation are separate tasks. The schema
represents the prepared variants; it does not establish that they have passed review.

Requirements: [PER-01 to PER-08](../../requirements/map-vqa-anforderungen.md).
