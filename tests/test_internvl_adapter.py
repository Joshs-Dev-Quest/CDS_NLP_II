"""Pure local tiling checks and mocked inference; no ML libraries or weights."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nlp_project.models.config import load_model_config
from nlp_project.models.contracts import InferenceInput, ModelOutput
from nlp_project.models.internvl import InternVLAdapter, select_tile_grid
from nlp_project.models.prompts import build_prompt

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_model_config(ROOT / "configs/models.toml")


@pytest.fixture
def request_input(tmp_path):
    return InferenceInput(
        original_question_id="q1",
        map_id="map1",
        question="  Where is A relative to B?\n",
        image_path=tmp_path / "map.png",
    )


@pytest.mark.parametrize(
    "size,grid",
    [
        ((128, 128), (1, 1)),
        ((448, 448), (1, 1)),
        ((896, 448), (2, 1)),
        ((448, 896), (1, 2)),
        ((1792, 1792), (3, 3)),
        ((1792, 1344), (4, 3)),
    ],
)
def test_grid_respects_shape_and_resolution(config, size, grid):
    assert select_tile_grid(*size, config.internvl.preprocessing) == grid


def test_grid_respects_bounds_and_rejects_empty_image(config):
    settings = config.internvl.preprocessing
    assert select_tile_grid(3000, 100, replace(settings, max_tiles=1)) == (1, 1)
    assert select_tile_grid(100, 100, replace(settings, min_tiles=4)) == (2, 2)
    with pytest.raises(ValueError, match="dimensions"):
        select_tile_grid(0, 448, settings)


@pytest.fixture
def backend(monkeypatch):
    operations = []
    opened = []

    class Image:
        def __init__(self, size, label):
            self.size, self.label, self.closed = size, label, False
            opened.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def convert(self, mode):
            operations.append(("convert", mode))
            return Image(self.size, "rgb")

        def resize(self, size, *, resample):
            operations.append(("resize", size, resample))
            return Image(size, "resized")

        def crop(self, box):
            operations.append(("crop", box))
            return Image((box[2] - box[0], box[3] - box[1]), box)

    source_size = [896, 448]
    image_module = SimpleNamespace(
        open=Mock(side_effect=lambda path: Image(tuple(source_size), "source")),
        Resampling=SimpleNamespace(BICUBIC="bicubic"),
    )
    transform = Mock(side_effect=lambda image: (image.size, image.label))
    transforms = SimpleNamespace(
        Compose=Mock(return_value=transform),
        ToTensor=Mock(),
        Normalize=Mock(),
    )
    active = []

    @contextmanager
    def inference_mode():
        active.append(True)
        try:
            yield
        finally:
            active.pop()

    pixels = SimpleNamespace(shape=(3, 3, 448, 448))
    pixels.to = Mock(return_value=pixels)

    def stack(tensors):
        pixels.shape = (len(tensors), 3, 448, 448)
        return pixels

    torch = SimpleNamespace(
        device=Mock(return_value=SimpleNamespace(type="cuda", index=0)),
        cuda=SimpleNamespace(
            is_available=Mock(return_value=True), device_count=Mock(return_value=2)
        ),
        bfloat16=object(),
        float32=object(),
        stack=Mock(side_effect=stack),
        inference_mode=Mock(side_effect=inference_mode),
    )

    class Conversation:
        roles = ("user", "assistant")
        sep = "<end>\n"
        system_message = "native system"

        def __init__(self):
            self.messages = []

        def append_message(self, role, content):
            self.messages.append((role, content))

        def get_prompt(self):
            return self.system_message + repr(self.messages)

    encoded = {"input_ids": Mock(), "attention_mask": Mock()}
    tokenizer = Mock(return_value=encoded)
    tokenizer.convert_tokens_to_ids.side_effect = {
        "<IMG_CONTEXT>": 99,
        "<end>": 100,
    }.__getitem__
    tokenizer.batch_decode.return_value = ["  North.\n"]
    model = Mock(
        conv_template=Conversation(), num_image_token=2, system_message="native system"
    )

    def generate(**kwargs):
        assert active, "generation must run in inference mode"
        return [[7, 8, 100]]

    model.generate.side_effect = generate
    tokenizer_class = SimpleNamespace(from_pretrained=Mock(return_value=tokenizer))
    model_class = SimpleNamespace(from_pretrained=Mock(return_value=model))
    importer = Mock(
        return_value=(torch, image_module, transforms, tokenizer_class, model_class)
    )
    monkeypatch.setattr("nlp_project.models.internvl._import_backend", importer)
    return SimpleNamespace(**locals())


def test_load_is_explicit_pinned_and_idempotent(config, backend):
    adapter = InternVLAdapter(config.internvl, config.generation, config.runtime)
    adapter.close()
    backend.importer.assert_not_called()
    adapter.load()
    adapter.load()
    backend.importer.assert_called_once()
    pinned = dict(
        revision=config.internvl.revision,
        code_revision=config.internvl.revision,
        trust_remote_code=True,
    )
    backend.tokenizer_class.from_pretrained.assert_called_once_with(
        config.internvl.model_id,
        **pinned,
        use_fast=False,
    )
    backend.model_class.from_pretrained.assert_called_once_with(
        config.internvl.model_id,
        **pinned,
        torch_dtype=backend.torch.bfloat16,
        device_map={"": "cuda:0"},
        low_cpu_mem_usage=True,
        use_flash_attn=False,
    )
    backend.model.eval.assert_called_once()
    assert backend.model.img_context_token_id == 99
    backend.transforms.Normalize.assert_called_once_with(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    backend.transforms.Compose.assert_called_once_with(
        [
            backend.transforms.ToTensor.return_value,
            backend.transforms.Normalize.return_value,
        ]
    )


@pytest.mark.parametrize(
    "size,thumbnail,count",
    [
        ((448, 448), True, 1),
        ((896, 448), True, 3),
        ((896, 448), False, 2),
        ((1792, 1344), True, 13),
    ],
)
def test_preprocessing_counts_normalizes_and_closes_images(
    config, backend, request_input, size, thumbnail, count
):
    backend.source_size[:] = size
    model_config = replace(
        config.internvl,
        preprocessing=replace(config.internvl.preprocessing, use_thumbnail=thumbnail),
    )
    adapter = InternVLAdapter(model_config, config.generation, config.runtime)
    adapter.load()
    adapter.generate(request_input)
    backend.image_module.open.assert_called_once_with(request_input.image_path)
    assert backend.operations[0] == ("convert", "RGB")
    assert backend.transform.call_count == count
    tensors = backend.torch.stack.call_args.args[0]
    assert all(shape == (448, 448) for shape, label in tensors)
    backend.pixels.to.assert_called_once_with(
        device="cuda:0", dtype=backend.torch.bfloat16
    )
    assert all(image.closed for image in backend.opened)
    assert all(op[2] == "bicubic" for op in backend.operations if op[0] == "resize")


def test_tiles_are_row_major(config, backend, request_input):
    backend.source_size[:] = [896, 896]
    adapter = InternVLAdapter(config.internvl, config.generation, config.runtime)
    adapter.load()
    adapter.generate(request_input)
    assert [op[1] for op in backend.operations if op[0] == "crop"] == [
        (0, 0, 448, 448),
        (448, 0, 896, 448),
        (0, 448, 448, 896),
        (448, 448, 896, 896),
    ]


def test_native_prompt_greedy_generation_and_unsliced_raw_answer(
    config, backend, request_input
):
    adapter = InternVLAdapter(config.internvl, config.generation, config.runtime)
    adapter.load()
    result = adapter.generate(request_input)
    prompt = backend.tokenizer.call_args.args[0]
    expected_question = (
        "<img>"
        + "<IMG_CONTEXT>" * 6
        + "</img>\n"
        + build_prompt(request_input.question)
    )
    assert prompt == "native system" + repr(
        [("user", expected_question), ("assistant", None)]
    )
    backend.tokenizer.assert_called_once_with(prompt, return_tensors="pt")
    backend.model.generate.assert_called_once_with(
        pixel_values=backend.pixels,
        input_ids=backend.encoded["input_ids"].to.return_value,
        attention_mask=backend.encoded["attention_mask"].to.return_value,
        **config.generation.generation_kwargs(),
        eos_token_id=100,
        temperature=None,
        top_p=None,
        top_k=None,
        return_dict_in_generate=False,
        output_scores=False,
    )
    for tensor in backend.encoded.values():
        tensor.to.assert_called_once_with("cuda:0")
    backend.tokenizer.batch_decode.assert_called_once_with(
        [[7, 8, 100]],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    assert result == ModelOutput(
        raw_answer="  North.\n", generated_tokens=3, hit_token_limit=False
    )
    assert backend.active == []
    assert backend.model.conv_template.messages == []
    adapter.generate(replace(request_input, question="Different question?"))
    assert "Where is A" not in backend.tokenizer.call_args.args[0]
    assert repr("  North.\n") not in backend.tokenizer.call_args.args[0]
    assert backend.model.generate.call_count == 2


def test_empty_answers_and_budget_signal(config, backend, request_input):
    adapter = InternVLAdapter(
        config.internvl, replace(config.generation, max_new_tokens=3), config.runtime
    )
    backend.tokenizer.batch_decode.return_value = [""]
    adapter.load()
    assert adapter.generate(request_input) == ModelOutput(
        raw_answer="", generated_tokens=3, hit_token_limit=True
    )


def test_lifecycle_and_wrong_model(config, backend, request_input):
    with pytest.raises(ValueError, match="InternVLAdapter requires"):
        InternVLAdapter(config.qwen, config.generation, config.runtime)
    backend.importer.assert_not_called()
    adapter = InternVLAdapter(config.internvl, config.generation, config.runtime)
    with pytest.raises(RuntimeError, match="load"):
        adapter.generate(request_input)
    adapter.load()
    adapter.close()
    adapter.close()
    assert (
        adapter._model
        is adapter._tokenizer
        is adapter._torch
        is adapter._transform
        is adapter._image_module
        is None
    )
    with pytest.raises(RuntimeError, match="load"):
        adapter.generate(request_input)
    adapter.load()
    assert backend.model_class.from_pretrained.call_count == 2


@pytest.mark.parametrize("stage", ["tokenizer", "model", "eval"])
def test_partial_load_failure_cleanup_and_retry(config, backend, stage):
    operation = {
        "tokenizer": backend.tokenizer_class.from_pretrained,
        "model": backend.model_class.from_pretrained,
        "eval": backend.model.eval,
    }[stage]
    operation.side_effect = RuntimeError("load failed")
    adapter = InternVLAdapter(config.internvl, config.generation, config.runtime)
    with pytest.raises(RuntimeError, match="load failed"):
        adapter.load()
    assert (
        adapter._model
        is adapter._tokenizer
        is adapter._torch
        is adapter._transform
        is None
    )
    operation.side_effect = None
    adapter.load()


@pytest.mark.parametrize("stage", ["image", "transform", "generation"])
def test_input_failures_propagate_without_retry(config, backend, request_input, stage):
    operation = {
        "image": backend.image_module.open,
        "transform": backend.transform,
        "generation": backend.model.generate,
    }[stage]
    operation.side_effect = RuntimeError("input failed")
    adapter = InternVLAdapter(config.internvl, config.generation, config.runtime)
    adapter.load()
    with pytest.raises(RuntimeError, match="input failed"):
        adapter.generate(request_input)
    operation.assert_called_once()
    assert all(image.closed for image in backend.opened)
    assert backend.active == []
    adapter.close()


@pytest.mark.parametrize("available,count", [(False, 0), (True, 0)])
def test_invalid_cuda_fails_before_downloads(config, backend, available, count):
    backend.torch.cuda.is_available.return_value = available
    backend.torch.cuda.device_count.return_value = count
    adapter = InternVLAdapter(config.internvl, config.generation, config.runtime)
    with pytest.raises(RuntimeError, match="CUDA"):
        adapter.load()
    backend.model_class.from_pretrained.assert_not_called()
    backend.tokenizer_class.from_pretrained.assert_not_called()


def test_cpu_and_missing_dependencies(config, backend):
    backend.torch.device.return_value = SimpleNamespace(type="cpu", index=None)
    adapter = InternVLAdapter(
        config.internvl,
        config.generation,
        replace(config.runtime, device="cpu", dtype="float32"),
    )
    adapter.load()
    backend.torch.cuda.is_available.assert_not_called()
    assert (
        backend.model_class.from_pretrained.call_args.kwargs["torch_dtype"]
        is backend.torch.float32
    )
    adapter.close()
    backend.importer.side_effect = ImportError("torch missing")
    with pytest.raises(ImportError, match="--group inference"):
        adapter.load()


def test_smoke_requires_opt_in(backend, tmp_path):
    main = runpy.run_path(str(ROOT / "scripts/slurm/smoke_internvl.py"))["main"]
    with pytest.raises(SystemExit) as error:
        main(["--image", str(tmp_path / "missing.png"), "--question", "What?"])
    assert error.value.code == 2
    backend.importer.assert_not_called()


@pytest.mark.parametrize("scenario", ["success", "empty", "load_failure"])
def test_smoke_uses_adapter_and_always_closes(monkeypatch, tmp_path, capsys, scenario):
    main = runpy.run_path(str(ROOT / "scripts/slurm/smoke_internvl.py"))["main"]
    adapter = Mock()
    adapter.generate.return_value = ModelOutput(
        raw_answer="North" if scenario == "success" else ""
    )
    if scenario == "load_failure":
        adapter.load.side_effect = RuntimeError("load failed")
    monkeypatch.setitem(main.__globals__, "InternVLAdapter", Mock(return_value=adapter))
    image = tmp_path / "map.png"
    image.touch()
    args = [
        "--run-gpu-smoke",
        "--config",
        str(ROOT / "configs/models.toml"),
        "--image",
        str(image),
        "--question",
        "What?",
    ]
    if scenario == "success":
        main(args)
        assert '"raw_answer": "North"' in capsys.readouterr().out
    else:
        with pytest.raises(RuntimeError):
            main(args)
    adapter.close.assert_called_once()
