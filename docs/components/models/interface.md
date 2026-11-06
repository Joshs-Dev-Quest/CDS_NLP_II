# Shared model interface and inputs

The contracts in `nlp_project.models` use the standard library and existing data
schemas. Importing them, constructing inputs, and running their tests do not
load models, download weights, decode images, or access GPUs.

## Dataset conversion

```python
from nlp_project.models.inputs import build_inference_inputs
from nlp_project.models.prompts import build_prompt

# dataset is a LoadedDataset returned by load_dataset(...).
inputs = build_inference_inputs(dataset)
for item in inputs:
    print(item.input_id, item.image_path, build_prompt(item.question))
```

The result is an immutable tuple of frozen `InferenceInput` records: each
original in dataset order, immediately followed by its variants in their
existing order. Originals without variants are included; empty datasets return
an empty tuple. Both models should receive this same collection.

`input_id` is `original:<question_id>` or `variant:<variant_id>`. The namespaces
avoid collisions when an original and a variant share an ID. IDs remain verbatim
and are not parsed by splitting on colons. Every record retains its original
question ID and map ID; variants also retain their variant ID and perturbation
type. Other evaluation metadata remains in the source dataset and can be joined
by those identifiers later.

Every variant inherits its original's absolute image path. Conversion neither
reads nor modifies images. It rejects duplicate IDs within either namespace,
misgrouped variants, and missing/extra groups or image mappings. File existence
and path containment remain the loader's responsibility. Sample sizes, semantic
perturbation quality, and human approval are not checked here.

## Prompt and adapter contract

`build_prompt(question)` applies the shared `map-vqa-v1` instruction and preserves
the question verbatim, including whitespace and character noise. The instruction
asks for complete lists/rankings and explicit ties. Reference answers are absent
from inference inputs. IDs and perturbation labels are tracking metadata and
must not be included in prompts.

`ModelAdapter` is a typing protocol, not a model implementation. Its lifecycle is:

1. Construct with model, runtime and generation configuration, without loading.
2. Explicitly call `load()` to prepare the pinned model and processors.
3. Call `generate(request)` once for each input using the shared text prompt and
   the model's native image/chat formatting, with a fresh conversation each time.
4. Call `close()` in a `finally` block, including after partial loading failures.

The protocol exposes `config` for the model identity/revision. Adapters return
`ModelOutput(raw_answer=..., generated_tokens=..., hit_token_limit=...)`.
Token count and limit status may be `None` when unavailable. Raw text must be
preserved without normalization; empty/whitespace outputs remain representable.
Generation failures propagate to the [runner](../pipeline/results.md) for explicit
error records. The runner handles timing, persistence and missing-answer
classification without retrying model calls. Scoring remains a separate stage.
A protocol describes these obligations; adapter contract tests
must verify that concrete implementations obey them.

## Local tests

`tests/test_model_inputs.py` checks identifiers, ordering, all perturbation types,
shared images, unchanged data, invalid links, reference-answer exclusion and
verbatim prompts. A fake adapter exercises the interface. An isolated import
check blocks ML-library imports to guard the lightweight boundary. Test-only
variant strings test routing and are not research annotations.

Normal tests and PR CI must continue to use fakes/mocks. Real model verification
will be an explicitly invoked GPU-server command outside ordinary tests.
