# Qwen adapter

`nlp_project.models.qwen.QwenAdapter` implements the shared adapter contract.
The [pipeline and CLI](../pipeline/cli.md) can invoke it with `--models qwen`. Import and construction use no
ML libraries; only an explicit `load()` imports the optional dependencies and
loads weights. The ordinary tests mock this boundary completely.

## Loading and inference

Construct the adapter with the Qwen, generation, and runtime sections returned
by `load_model_config`. Call `load()` once and `close()` in a `finally` block.
Repeated loading is a no-op until closed; cleanup also handles partial failures.

Weights and processor/tokenizer use the configured exact revision. Loading
uses the configured device and dtype, PyTorch SDPA attention, and evaluation
mode. CUDA availability is checked before accessing the model repository.
There is no silent fallback to another device or precision.

Each input becomes a fresh single-turn conversation using the shared prompt
and Qwen's native chat template. The local image is opened read-only, converted
to RGB, and passed to the pinned processor with the configured pixel bounds.
The processor performs resizing and normalization; the source file is unchanged.
For this image-only path, no separate qwen-vl-utils preprocessing is needed.

Generation runs once in `torch.inference_mode()` with sampling disabled, one
beam and one returned sequence. Sampling defaults from the checkpoint are
cleared. The input token prefix is removed before decoding. Special tokens
are skipped, tokenization-space cleanup is disabled, and the resulting text
is otherwise preserved, including empty answers.

`generated_tokens` counts output tokens, including generated special tokens.
`hit_token_limit` reports whether the output reached `max_new_tokens`; this is
a conservative signal for inspection, not proof of truncation (EOS can occur
at the boundary). Exceptions propagate without automatic retry.

The implementation follows the [Transformers 4.51.3 Qwen documentation](https://huggingface.co/docs/transformers/v4.51.3/model_doc/qwen2_5_vl)
and the [pinned model card](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/README.md).

## Explicit GPU smoke check

On the GPU server, from the repository root, supply a real local map image and
a question appropriate to that map:

```sh
uv run --locked --group inference python scripts/smoke_qwen.py \
  --run-gpu-smoke \
  --image /path/to/map.png \
  --question "Which location is north of the station?"
```

This command can download the pinned weights and run one generation. It is
outside pytest discovery and is not called by the PR workflow, `make test`, or
`make test-integration`. Without `--run-gpu-smoke` it refuses to load the model.
`--help` is safe without inference dependencies. An alternate TOML file can be
passed with `--config`; the smoke command requires a CUDA device.

It prints model/revision, runtime and generation settings, raw answer, token
count and limit flag as JSON. An empty answer or an exception fails the check;
it does not grade scientific correctness. Output is not a main-experiment
result. The provisional output limit remains provisional after a smoke run.

Real GPU execution is still pending. Mock tests check adapter wiring, settings,
answer extraction, independent requests and cleanup, not real tensor shapes,
model compatibility, GPU memory requirements or answer quality. Those need the
server smoke check and later calibration pilot.
