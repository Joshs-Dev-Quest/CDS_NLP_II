# Model configuration (local preparation)

This implements the configuration foundation for MOD-01–03 and MOD-06.
Qwen and InternVL adapters are connected through the [pipeline and CLI](pipeline-cli.md).
GPU compatibility, output
length calibration (MOD-04), and runtime estimates (MOD-07) remain pending.

## Local use

Normal development stays lightweight: `uv sync --locked` installs no inference
group. Configuration uses only the Python standard library and can be checked
without downloading weights or accessing CUDA:

```python
from nlp_project.models.config import load_model_config

config = load_model_config("configs/models.toml")
print(config.qwen.revision)
print(config.generation.generation_kwargs())
```

Paths are relative to the repository root in this example. Missing/unknown
fields, floating revisions, sampling, multiple beams/outputs and invalid
preprocessing values are rejected. `require_calibrated_output()` rejects the
checked-in provisional limit; the future main runner must call it.

## Dependencies

`pyproject.toml` contains an opt-in `inference` group; `uv.lock` records the
resolved versions and artifact hashes. Install it when needed:

```sh
uv sync --locked --group inference
```

The prepared baseline pairs PyTorch 2.7.1 with torchvision 0.22.1 and uses
Transformers 4.51.3, which includes Qwen2.5-VL while retaining the Transformers
4 API used by InternVL's custom code. Accelerate, timm and einops support model
loading; Pillow and qwen-vl-utils support image inputs. No FlashAttention or
video-specific extras are required by this baseline. The InternVL adapter
explicitly sets `use_flash_attn=False`.

Dependency resolution is not a model compatibility test. The GPU server must
verify driver/CUDA compatibility, model loading, image processing, memory use,
and generation for both models. The current Docker build does not install this
optional group or expose GPUs; GPU execution setup belongs to the later CLI
integration step. With uv, use `--group inference` on runtime commands too so
automatic environment synchronization retains these packages.

## Reproducibility settings

The model revision hashes were read from the Hugging Face model API on
2026-11-05. They identify immutable snapshots:

| Model | Revision |
| --- | --- |
| Qwen/Qwen2.5-VL-7B-Instruct | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| OpenGVLab/InternVL3-8B | `853e3a797a661694b1b8ece0cb72dc2b23e3dac9` |

Each revision applies to weights, tokenizer, processor, and model-supplied code.
Adapters must pass `revision` for every load and `code_revision` when loading
remote code. Qwen uses built-in Transformers code; InternVL requires its pinned
custom code. See the pinned [Qwen card](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/README.md)
and [InternVL card](https://huggingface.co/OpenGVLab/InternVL3-8B/blob/853e3a797a661694b1b8ece0cb72dc2b23e3dac9/README.md).

The prepared target is `cuda:0` with `bfloat16`. These values describe the
future server run, not the local machine. Loading configuration does not probe
hardware. CPU experiments require an explicit `cpu`/`float32` configuration.
Adapters must use evaluation/inference mode, without training or fine-tuning.

Greedy decoding is explicit: `do_sample=false`, `num_beams=1`, and
`num_return_sequences=1`. The runner must later enforce one call per input.
Greedy decoding alone does not guarantee identical results across hardware.

Qwen retains its pinned processor's pixel bounds (3,136–12,845,056); other
processor settings come from that same snapshot. InternVL uses RGB, bicubic
resizing, ImageNet normalization (mean 0.485/0.456/0.406; standard deviation
0.229/0.224/0.225), 448-pixel tiles, 1–12 dynamic tiles and an additional
thumbnail when more than one tile is produced, following its pinned card.
Preprocessing must remain fixed for an original and all its variants. Source
image files must remain unchanged.

`max_new_tokens=1024` is **provisional**, not a calibrated scientific choice.
Keep `output_limit_provisional=true` until the GPU pilot checks the longest
observed MapVerse answer types, including lists and rankings. Record the pilot
evidence and final limit before setting the flag to false. No measured runtime
or claim of GPU validation is supplied by this configuration.
