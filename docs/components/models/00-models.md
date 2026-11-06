# Models

Both adapters consume the same ordered inputs, use fixed revisions and greedy
decoding, and return raw answers through a shared interface. The pipeline runs
selected models sequentially. Construction and configuration validation are
lightweight; explicit loading is the boundary that imports inference libraries
and may download weights.

**Status:** implemented and tested locally with mocks. Real GPU compatibility,
loading/generation, memory behavior and calibration still need server evidence.

## Reading order

| Question | Guide |
| --- | --- |
| Which model/configuration fields are fixed? | [Configuration](configuration.md) |
| How do originals/variants become independent requests? | [Shared interface](interface.md) |
| How does Qwen format images and extract answers? | [Qwen adapter](qwen.md) |
| How does InternVL tile images and generate answers? | [InternVL adapter](internvl.md) |
| How do I run both models and store results? | [Pipeline and results](../pipeline/00-pipeline.md) |
| Which checks still need a real GPU? | [Server validation](../../setup/server-validation.md) |

```mermaid
flowchart LR
    D[LoadedDataset] --> I[Shared inference inputs]
    C[Pinned model configuration] --> Q[Qwen adapter]
    C --> V[InternVL adapter]
    I --> Q
    I --> V
    Q --> O[Raw model output]
    V --> O
```

Reference answers stay outside inference prompts. Every variant uses its
original's image. The adapters do not score answers or perform training; the
[runner](../pipeline/results.md) preserves missing answers and exceptions.
