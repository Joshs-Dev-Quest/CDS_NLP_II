# Question variant schema

`nlp_project.data.schema.QuestionVariant` describes one prepared linguistic
variant of an [original question](original-question-schema.md). It is an
immutable, keyword-only dataclass using the standard library.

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

This schema defines types only and does not enforce them at runtime. Later
validation must require non-empty IDs, question and reference answer, unique
variant IDs, an existing original question, and the condition-specific fields
shown above. Paraphrase and noise reference answers must match the original.

The full experiment requires three paraphrases and three noise variants per
original (one per noise operation), plus one inversion per eligible original.
These are dataset-level checks, not responsibilities of a single variant.

The [CSV reader](csv-loading.md) reads files without schema conversion.
Variant generation, edit-position provenance, independent review records,
schema conversion, validation and evaluation are separate tasks. The schema represents
the prepared variants; it does not establish that they have passed review.

Requirements: [PER-01 to PER-08](../requirements/map-vqa-anforderungen.md).
