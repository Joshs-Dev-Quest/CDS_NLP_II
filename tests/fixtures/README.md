# MapVerse test records

`mapverse-original-questions.csv` contains records 22 and 58 (one-based,
excluding the header) from the official
[MapVerse CSV](https://github.com/CoRAL-ASU/MapVerse/blob/main/data/typed_questions.csv),
downloaded on 2026-10-31. All field values are unchanged; CSV quoting was
rewritten with Python's CSV writer. No images are included.

SHA-256 of the complete downloaded source:
`6ed2dc0ef5d989c57c2d8c056b61092792918a18deefb8ab4cf734431e4fad77`.

Tests convert these records into schema inputs. IDs refer to the source record
numbers. Legend booleans are explicit test parameters, not research annotations.
Variant tests reuse the original question and answer text as field values;
they do not create or certify paraphrases, noise variants or inversions.
Invalid inputs are produced by removing or replacing individual fields.
CSV conversion tests serialize those same field values to temporary prepared
CSV files. Source category names are explicitly converted in the test setup;
this does not supply or approve the research annotations.
Complete-loader tests use the same approach, adding temporary placeholder files
for image paths. These test file existence, not image contents or model inference.

These fixtures test the data contract only, not the semantic correctness of
annotations or perturbations. They require no network access or model inference.
