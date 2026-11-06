"""Lazy Qwen2.5-VL adapter for one image/question at a time."""

from nlp_project.models.config import GenerationConfig, ModelConfig, RuntimeConfig
from nlp_project.models.contracts import InferenceInput, ModelOutput
from nlp_project.models.prompts import build_prompt


def _import_backend():
    """Import optional dependencies only on an explicit load()."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    return torch, Image, AutoProcessor, Qwen2_5_VLForConditionalGeneration


class QwenAdapter:
    """Implement ModelAdapter without downloading or allocating at construction.

    The pinned processor handles image resizing and normalization. No video
    inputs, quantization, batching, or conversation history are supported here.
    """

    def __init__(
        self,
        config: ModelConfig,
        generation: GenerationConfig,
        runtime: RuntimeConfig,
    ) -> None:
        if config.model_id != "Qwen/Qwen2.5-VL-7B-Instruct":
            raise ValueError("QwenAdapter requires Qwen2.5-VL-7B-Instruct")
        self._config = config
        self._generation = generation
        self._runtime = runtime
        self._model = None
        self._processor = None
        self._torch = None
        self._image_module = None

    @property
    def config(self) -> ModelConfig:
        return self._config

    def load(self) -> None:
        """Load once, pinning both weights and processor/tokenizer to one SHA."""
        if self._model is not None:
            return
        try:
            torch, image_module, processor_class, model_class = _import_backend()
        except ImportError as error:
            raise ImportError(
                "Qwen inference requires the inference dependency group: "
                "uv sync --locked --group inference"
            ) from error

        device = torch.device(self._runtime.device)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("configured CUDA device is unavailable")
            if device.index is not None and device.index >= torch.cuda.device_count():
                raise RuntimeError("configured CUDA device index is unavailable")

        self._torch = torch
        self._image_module = image_module
        try:
            self._processor = processor_class.from_pretrained(
                self.config.model_id,
                revision=self.config.revision,
                trust_remote_code=False,
                min_pixels=self.config.preprocessing.min_pixels,
                max_pixels=self.config.preprocessing.max_pixels,
            )
            self._model = model_class.from_pretrained(
                self.config.model_id,
                revision=self.config.revision,
                trust_remote_code=False,
                torch_dtype=getattr(torch, self._runtime.dtype),
                device_map={"": self._runtime.device},
                attn_implementation="sdpa",
            )
            self._model.eval()
        except BaseException:
            self.close()
            raise

    def generate(self, request: InferenceInput) -> ModelOutput:
        """Generate once and decode only tokens following the input prompt."""
        if self._model is None:
            raise RuntimeError("call load() before generate()")

        # Use a new conversation for every original and variant. Metadata and
        # reference answers never enter the model's prompt.
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": build_prompt(request.question)},
                ],
            }
        ]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        with self._image_module.open(request.image_path) as source:
            with source.convert("RGB") as image:
                inputs = self._processor(
                    text=[text], images=[image], padding=True, return_tensors="pt"
                )
        # Move tensors without casting token IDs to the model's floating dtype.
        inputs = inputs.to(self._runtime.device)
        with self._torch.inference_mode():
            sequences = self._model.generate(
                **inputs,
                **self._generation.generation_kwargs(),
                # Clear checkpoint sampling defaults; greedy settings win.
                temperature=None,
                top_p=None,
                top_k=None,
                return_dict_in_generate=False,
                output_scores=False,
            )
        generated = sequences[0][inputs["input_ids"].shape[-1] :]
        count = len(generated)
        raw_answer = self._processor.batch_decode(
            [generated], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return ModelOutput(
            raw_answer=raw_answer,
            generated_tokens=count,
            # Conservative pilot signal: reaching the budget warrants inspection,
            # even if EOS coincides with the last allowed token.
            hit_token_limit=count >= self._generation.max_new_tokens,
        )

    def close(self) -> None:
        """Drop owned references; safe before load, after failure, and repeatedly.

        PyTorch may retain freed memory in its allocator cache for reuse. This
        does not flush the process-wide cache or affect other adapters.
        """
        self._model = None
        self._processor = None
        self._image_module = None
        self._torch = None
