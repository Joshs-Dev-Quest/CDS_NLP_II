"""Lazy InternVL3 adapter with deterministic image tiling and native prompts."""

from copy import deepcopy

from nlp_project.models.config import (
    GenerationConfig,
    InternVLPreprocessing,
    ModelConfig,
    RuntimeConfig,
)
from nlp_project.models.contracts import InferenceInput, ModelOutput
from nlp_project.models.prompts import build_prompt


def _import_backend():
    import torch
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModel, AutoTokenizer

    return torch, Image, transforms, AutoTokenizer, AutoModel


def select_tile_grid(
    width: int, height: int, settings: InternVLPreprocessing
) -> tuple[int, int]:
    """Choose columns/rows using the pinned card's aspect and area rules.

    Candidate traversal is explicit (tile count, columns, rows) so otherwise
    equal choices are reproducible. Large images may use more tiles on an
    aspect-ratio tie; small images retain the smaller matching grid.
    """
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    grids = sorted(
        (
            (columns, rows)
            for columns in range(1, settings.max_tiles + 1)
            for rows in range(1, settings.max_tiles + 1)
            if settings.min_tiles <= columns * rows <= settings.max_tiles
        ),
        key=lambda grid: (grid[0] * grid[1], grid[0], grid[1]),
    )
    gaps = {grid: abs(width / height - grid[0] / grid[1]) for grid in grids}
    closest = min(gaps.values())
    matches = [grid for grid in grids if gaps[grid] == closest]
    chosen = matches[0]
    for columns, rows in matches[1:]:
        if width * height > settings.image_size**2 * columns * rows / 2:
            chosen = (columns, rows)
    return chosen


class InternVLAdapter:
    """Single-image adapter; construction never imports ML libraries or loads."""

    def __init__(
        self, config: ModelConfig, generation: GenerationConfig, runtime: RuntimeConfig
    ) -> None:
        if config.model_id != "OpenGVLab/InternVL3-8B":
            raise ValueError("InternVLAdapter requires InternVL3-8B")
        self._config = config
        self._generation = generation
        self._runtime = runtime
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._image_module = None
        self._transform = None

    @property
    def config(self) -> ModelConfig:
        return self._config

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            torch, image_module, transforms, tokenizer_class, model_class = (
                _import_backend()
            )
        except ImportError as error:
            raise ImportError(
                "InternVL inference requires the inference dependency group: "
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
            self._transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                    ),
                ]
            )
            pinned = {
                "revision": self.config.revision,
                "code_revision": self.config.revision,
                "trust_remote_code": True,
            }
            self._tokenizer = tokenizer_class.from_pretrained(
                self.config.model_id, **pinned, use_fast=False
            )
            self._model = model_class.from_pretrained(
                self.config.model_id,
                **pinned,
                torch_dtype=getattr(torch, self._runtime.dtype),
                device_map={"": self._runtime.device},
                low_cpu_mem_usage=True,
                use_flash_attn=False,
            )
            self._model.eval()
            self._model.img_context_token_id = self._tokenizer.convert_tokens_to_ids(
                "<IMG_CONTEXT>"
            )
        except BaseException:
            self.close()
            raise

    def _pixel_values(self, image_path):
        settings = self.config.preprocessing
        size = settings.image_size
        tensors = []
        with self._image_module.open(image_path) as source:
            with source.convert("RGB") as image:
                columns, rows = select_tile_grid(*image.size, settings)
                interpolation = self._image_module.Resampling.BICUBIC
                with image.resize(
                    (columns * size, rows * size), resample=interpolation
                ) as resized:
                    for row in range(rows):
                        for column in range(columns):
                            box = (
                                column * size,
                                row * size,
                                (column + 1) * size,
                                (row + 1) * size,
                            )
                            with resized.crop(box) as tile:
                                tensors.append(self._transform(tile))
                if settings.use_thumbnail and columns * rows > 1:
                    with image.resize(
                        (size, size), resample=interpolation
                    ) as thumbnail:
                        tensors.append(self._transform(thumbnail))
        return self._torch.stack(tensors).to(
            device=self._runtime.device, dtype=getattr(self._torch, self._runtime.dtype)
        )

    def generate(self, request: InferenceInput) -> ModelOutput:
        if self._model is None:
            raise RuntimeError("call load() before generate()")
        pixels = self._pixel_values(request.image_path)
        # Use a fresh native conversation and expand exactly one image prefix.
        # Calling generate directly retains tokens/spacing that chat() discards.
        conversation = deepcopy(self._model.conv_template)
        conversation.messages = []
        conversation.system_message = self._model.system_message
        image_tokens = "<IMG_CONTEXT>" * (self._model.num_image_token * pixels.shape[0])
        question = f"<img>{image_tokens}</img>\n{build_prompt(request.question)}"
        conversation.append_message(conversation.roles[0], question)
        conversation.append_message(conversation.roles[1], None)
        encoded = self._tokenizer(conversation.get_prompt(), return_tensors="pt")
        eos_id = self._tokenizer.convert_tokens_to_ids(conversation.sep.strip())
        with self._torch.inference_mode():
            sequences = self._model.generate(
                pixel_values=pixels,
                input_ids=encoded["input_ids"].to(self._runtime.device),
                attention_mask=encoded["attention_mask"].to(self._runtime.device),
                **self._generation.generation_kwargs(),
                eos_token_id=eos_id,
                temperature=None,
                top_p=None,
                top_k=None,
                return_dict_in_generate=False,
                output_scores=False,
            )
        # The pinned wrapper generates from inputs_embeds: outputs already
        # contain only new tokens. Unlike Qwen, do not slice off prompt length.
        generated = sequences[0]
        raw_answer = self._tokenizer.batch_decode(
            [generated], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return ModelOutput(
            raw_answer=raw_answer,
            generated_tokens=len(generated),
            hit_token_limit=len(generated) >= self._generation.max_new_tokens,
        )

    def close(self) -> None:
        """Drop owned references, including after partial load; safe repeatedly."""
        self._model = None
        self._tokenizer = None
        self._transform = None
        self._image_module = None
        self._torch = None
