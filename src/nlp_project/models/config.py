"""Load experiment configuration without importing inference dependencies.

One model revision applies to weights, tokenizer, processor and remote code.
Future adapters must pass it to every from_pretrained call (including
code_revision for remote code), use eval/inference mode, and preserve source
images. Validation here does not establish GPU compatibility or calibration.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
import re
import tomllib


def _positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, kw_only=True)
class GenerationConfig:
    do_sample: bool
    num_beams: int
    num_return_sequences: int
    max_new_tokens: int
    output_limit_provisional: bool

    def __post_init__(self) -> None:
        if self.do_sample is not False:
            raise ValueError("do_sample must be false (MOD-03)")
        for name in ("num_beams", "num_return_sequences"):
            value = getattr(self, name)
            if type(value) is not int or value != 1:
                raise ValueError(f"{name} must be 1 (MOD-03)")
        _positive_int("max_new_tokens", self.max_new_tokens)
        if type(self.output_limit_provisional) is not bool:
            raise ValueError("output_limit_provisional must be a boolean")

    def generation_kwargs(self) -> dict[str, bool | int]:
        """Settings for generation; calibration metadata is not a model kwarg."""
        return {
            key: value
            for key, value in asdict(self).items()
            if key != "output_limit_provisional"
        }


@dataclass(frozen=True, kw_only=True)
class RuntimeConfig:
    device: str
    dtype: str

    def __post_init__(self) -> None:
        if not isinstance(self.device, str) or not re.fullmatch(
            r"cpu|cuda(?::[0-9]+)?", self.device
        ):
            raise ValueError("device must be cpu, cuda, or cuda:<index>")
        if self.dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("dtype must be float32, float16, or bfloat16")
        if self.device == "cpu" and self.dtype != "float32":
            raise ValueError("use float32 for the CPU configuration")


@dataclass(frozen=True, kw_only=True)
class QwenPreprocessing:
    min_pixels: int
    max_pixels: int

    def __post_init__(self) -> None:
        _positive_int("min_pixels", self.min_pixels)
        _positive_int("max_pixels", self.max_pixels)
        if self.min_pixels > self.max_pixels:
            raise ValueError("min_pixels must not exceed max_pixels")


@dataclass(frozen=True, kw_only=True)
class InternVLPreprocessing:
    image_size: int
    min_tiles: int
    max_tiles: int
    use_thumbnail: bool

    def __post_init__(self) -> None:
        if type(self.image_size) is not int or self.image_size != 448:
            raise ValueError("image_size must be 448 for InternVL3-8B")
        _positive_int("min_tiles", self.min_tiles)
        _positive_int("max_tiles", self.max_tiles)
        if self.min_tiles > self.max_tiles:
            raise ValueError("min_tiles must not exceed max_tiles")
        if type(self.use_thumbnail) is not bool:
            raise ValueError("use_thumbnail must be a boolean")


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    model_id: str
    revision: str
    trust_remote_code: bool
    preprocessing: QwenPreprocessing | InternVLPreprocessing

    def __post_init__(self) -> None:
        if not isinstance(self.revision, str) or not re.fullmatch(
            r"[0-9a-f]{40}", self.revision
        ):
            raise ValueError("revision must be a full 40-character commit hash")
        if self.model_id == "Qwen/Qwen2.5-VL-7B-Instruct":
            expected_type, remote_code = QwenPreprocessing, False
        elif self.model_id == "OpenGVLab/InternVL3-8B":
            expected_type, remote_code = InternVLPreprocessing, True
        else:
            raise ValueError("model_id must name one of the two MOD-01 models")
        if not isinstance(self.preprocessing, expected_type):
            raise ValueError("preprocessing does not match model_id")
        if self.trust_remote_code is not remote_code:
            raise ValueError("trust_remote_code does not match model_id")


@dataclass(frozen=True, kw_only=True)
class InferenceConfig:
    generation: GenerationConfig
    runtime: RuntimeConfig
    qwen: ModelConfig
    internvl: ModelConfig

    def require_calibrated_output(self) -> None:
        """Main-experiment callers must reject provisional output limits."""
        if self.generation.output_limit_provisional:
            raise ValueError("output limit is provisional; run the MOD-04 pilot first")


def load_model_config(
    path: str | Path, *, content: bytes | None = None
) -> InferenceConfig:
    """Read strict TOML config locally; no network, weights, or GPU required."""
    if content is None:
        content = Path(path).read_bytes()
    data = tomllib.loads(content.decode("utf-8"))
    if set(data) != {"generation", "runtime", "qwen", "internvl"}:
        raise ValueError("expected generation, runtime, qwen, and internvl sections")
    try:
        models = {}
        for name, preprocessing_type in (
            ("qwen", QwenPreprocessing),
            ("internvl", InternVLPreprocessing),
        ):
            fields = dict(data[name])
            preprocessing = preprocessing_type(**fields.pop("preprocessing"))
            models[name] = ModelConfig(**fields, preprocessing=preprocessing)
        return InferenceConfig(
            generation=GenerationConfig(**data["generation"]),
            runtime=RuntimeConfig(**data["runtime"]),
            **models,
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"invalid model configuration: {error}") from error
