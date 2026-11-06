# InternVL adapter

`nlp_project.models.internvl.InternVLAdapter` implements the same interface as
Qwen. Import and construction are lightweight; `load()` is the explicit model
loading boundary. The [pipeline and CLI](../pipeline/cli.md) can invoke it with `--models internvl`.

## Loading and images

Pass model, generation and runtime configuration to the constructor. Both
tokenizer and weights use the configured revision, including `code_revision`
for model-supplied code. Loading uses `trust_remote_code=True`, a slow tokenizer,
the configured device/dtype, evaluation mode, and `use_flash_attn=False`.
CUDA availability is checked before downloads. Cleanup drops owned references
and tolerates partial loading failures; it does not flush global allocator caches.

The source image is opened read-only and converted to RGB. The adapter chooses
a grid within the configured tile bounds, matching aspect ratio and using image
area to resolve ties. Traversal is ordered by tile count, columns, then rows
for reproducibility. The grid is resized with bicubic interpolation and split
into 448-pixel tiles in row order. When enabled, a full-image thumbnail is added
only for multi-tile grids. The maximum of 12 tiles excludes this thumbnail.
Tiles are converted to tensors and normalized with ImageNet mean/std before
stacking and transferring to the configured device and precision.

These preprocessing choices follow the [pinned model card](https://huggingface.co/OpenGVLab/InternVL3-8B/blob/853e3a797a661694b1b8ece0cb72dc2b23e3dac9/README.md).
All originals and variants use the same settings; source images are unchanged.

## Generation and output

Each call uses a fresh copy of the native conversation template, its system
message and stop token, and the shared question prompt. The image prefix is
expanded to the model's required context tokens for every tile, including the
thumbnail. IDs, reference answers and prior turns are excluded.

The adapter follows the prompt preparation in the [pinned model implementation](https://huggingface.co/OpenGVLab/InternVL3-8B/blob/853e3a797a661694b1b8ece0cb72dc2b23e3dac9/modeling_internvl_chat.py)
and calls its `generate()` method directly. This preserves token counts and
raw spacing that its higher-level chat wrapper discards. Its embedding-based
generation already returns new tokens only: no prompt-length slicing is applied.
Decoding removes special tokens but disables whitespace cleanup. Empty outputs
remain representable, and errors propagate without retries.

Generation uses inference mode and the configured greedy settings. Token counts
include generated special tokens. The limit flag is conservative: reaching the
budget merits inspection, even when a stop token occurs at that boundary.

## Explicit GPU smoke check

On the GPU server, from the repository root, supply a real map and suitable question:

```sh
uv run --locked --group inference python scripts/smoke_internvl.py \
  --run-gpu-smoke \
  --image /path/to/map.png \
  --question "Which location is north of the station?"
```

This can download weights and performs one generation. It prints JSON containing
model/revision, runtime and generation settings, and output. Empty answers or
exceptions fail the check. The smoke check does not grade answer correctness or
calibrate the provisional output limit.

Without `--run-gpu-smoke`, model loading is refused. `--help` is safe without ML
dependencies. The script is outside pytest discovery and PR CI; Docker integration
test flags do not enable it. `--config` selects another CUDA configuration.

Local tests use mock models, tokenizers, tensor operations and images. They check
tiling, preprocessing calls, prompt assembly, answer extraction and cleanup.
The import guard also covers this adapter. Actual image/tensor processing,
custom-code compatibility, GPU memory use and inference remain to be verified
on the server. No GPU validation or pilot result is claimed here.
