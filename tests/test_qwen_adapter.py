"""Qwen tests mock every model dependency and never load real weights."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from nlp_project.models.config import load_model_config
from nlp_project.models.contracts import InferenceInput, ModelOutput
from nlp_project.models.prompts import build_prompt
from nlp_project.models.qwen import QwenAdapter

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


@pytest.fixture
def backend(monkeypatch):
    active = []

    @contextmanager
    def inference_mode():
        active.append(True)
        try:
            yield
        finally:
            active.pop()

    torch = SimpleNamespace(
        device=Mock(return_value=SimpleNamespace(type="cuda", index=0)),
        cuda=SimpleNamespace(
            is_available=Mock(return_value=True), device_count=Mock(return_value=2)
        ),
        bfloat16=object(),
        float32=object(),
        inference_mode=Mock(side_effect=inference_mode),
    )
    image_module = MagicMock()
    source = image_module.open.return_value.__enter__.return_value
    rgb = source.convert.return_value.__enter__.return_value

    class Batch(dict):
        def __init__(self):
            super().__init__(
                input_ids=SimpleNamespace(shape=(1, 3)), pixel_values=object()
            )
            self.to = Mock(return_value=self)

    batch = Batch()
    processor = Mock(return_value=batch)
    processor.apply_chat_template.return_value = "native chat template"
    processor.batch_decode.return_value = ["  North.\n"]
    model = Mock()

    def generate(**kwargs):
        assert active, "generation must run in inference mode"
        return [[10, 11, 12, 20, 21]]

    model.generate.side_effect = generate
    processor_class = SimpleNamespace(from_pretrained=Mock(return_value=processor))
    model_class = SimpleNamespace(from_pretrained=Mock(return_value=model))
    importer = Mock(return_value=(torch, image_module, processor_class, model_class))
    monkeypatch.setattr("nlp_project.models.qwen._import_backend", importer)
    return SimpleNamespace(**locals())


def test_loading_is_explicit_pinned_and_idempotent(config, backend):
    adapter = QwenAdapter(config.qwen, config.generation, config.runtime)
    adapter.close()
    backend.importer.assert_not_called()
    adapter.load()
    adapter.load()
    backend.importer.assert_called_once()
    backend.processor_class.from_pretrained.assert_called_once_with(
        config.qwen.model_id,
        revision=config.qwen.revision,
        trust_remote_code=False,
        min_pixels=config.qwen.preprocessing.min_pixels,
        max_pixels=config.qwen.preprocessing.max_pixels,
    )
    backend.model_class.from_pretrained.assert_called_once_with(
        config.qwen.model_id,
        revision=config.qwen.revision,
        trust_remote_code=False,
        torch_dtype=backend.torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    )
    backend.model.eval.assert_called_once()
    assert adapter.config is config.qwen


def test_preprocessing_greedy_generation_and_answer_extraction(
    config, backend, request_input
):
    adapter = QwenAdapter(config.qwen, config.generation, config.runtime)
    adapter.load()
    result = adapter.generate(request_input)
    backend.image_module.open.assert_called_once_with(request_input.image_path)
    backend.source.convert.assert_called_once_with("RGB")
    backend.source.convert.return_value.__exit__.assert_called_once()
    backend.image_module.open.return_value.__exit__.assert_called_once()
    backend.processor.apply_chat_template.assert_called_once_with(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": build_prompt(request_input.question)},
                ],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    backend.processor.assert_called_once_with(
        text=["native chat template"],
        images=[backend.rgb],
        padding=True,
        return_tensors="pt",
    )
    backend.batch.to.assert_called_once_with("cuda:0")
    backend.model.generate.assert_called_once_with(
        **backend.batch,
        **config.generation.generation_kwargs(),
        temperature=None,
        top_p=None,
        top_k=None,
        return_dict_in_generate=False,
        output_scores=False,
    )
    backend.processor.batch_decode.assert_called_once_with(
        [[20, 21]],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    assert result == ModelOutput(
        raw_answer="  North.\n", generated_tokens=2, hit_token_limit=False
    )
    assert backend.active == []


def test_requests_have_independent_conversations(config, backend, request_input):
    adapter = QwenAdapter(config.qwen, config.generation, config.runtime)
    adapter.load()
    adapter.generate(request_input)
    adapter.generate(replace(request_input, question="Different question?"))
    messages = [
        call.args[0] for call in backend.processor.apply_chat_template.call_args_list
    ]
    assert all(len(conversation) == 1 for conversation in messages)
    assert messages[0] is not messages[1]
    assert messages[1][0]["content"][1]["text"] == build_prompt("Different question?")
    assert backend.model.generate.call_count == 2


def test_empty_answers_and_budget_flag(config, backend, request_input):
    adapter = QwenAdapter(
        config.qwen, replace(config.generation, max_new_tokens=2), config.runtime
    )
    backend.processor.batch_decode.return_value = [""]
    adapter.load()
    assert adapter.generate(request_input) == ModelOutput(
        raw_answer="",
        generated_tokens=2,
        hit_token_limit=True,
    )


def test_requires_load_and_releases_references(config, backend, request_input):
    adapter = QwenAdapter(config.qwen, config.generation, config.runtime)
    with pytest.raises(RuntimeError, match="load"):
        adapter.generate(request_input)
    adapter.load()
    adapter.close()
    adapter.close()
    assert (
        adapter._model
        is adapter._processor
        is adapter._torch
        is adapter._image_module
        is None
    )
    with pytest.raises(RuntimeError, match="load"):
        adapter.generate(request_input)
    adapter.load()
    assert backend.model_class.from_pretrained.call_count == 2


@pytest.mark.parametrize("stage", ["processor", "model", "eval"])
def test_partial_loading_failure_can_be_retried(config, backend, stage):
    operation = {
        "processor": backend.processor_class.from_pretrained,
        "model": backend.model_class.from_pretrained,
        "eval": backend.model.eval,
    }[stage]
    operation.side_effect = RuntimeError("load failed")
    adapter = QwenAdapter(config.qwen, config.generation, config.runtime)
    with pytest.raises(RuntimeError, match="load failed"):
        adapter.load()
    assert adapter._model is adapter._processor is adapter._torch is None
    adapter.close()
    operation.side_effect = None
    adapter.load()


@pytest.mark.parametrize("stage", ["image", "processor", "generation"])
def test_failures_propagate_without_retry(config, backend, request_input, stage):
    adapter = QwenAdapter(config.qwen, config.generation, config.runtime)
    adapter.load()
    operation = {
        "image": backend.image_module.open,
        "processor": backend.processor,
        "generation": backend.model.generate,
    }[stage]
    operation.side_effect = RuntimeError("input failed")
    with pytest.raises(RuntimeError, match="input failed"):
        adapter.generate(request_input)
    operation.assert_called_once()
    assert backend.active == []
    adapter.close()


@pytest.mark.parametrize("available,count", [(False, 0), (True, 0)])
def test_unavailable_cuda_fails_before_hub_access(config, backend, available, count):
    backend.torch.cuda.is_available.return_value = available
    backend.torch.cuda.device_count.return_value = count
    adapter = QwenAdapter(config.qwen, config.generation, config.runtime)
    with pytest.raises(RuntimeError, match="CUDA"):
        adapter.load()
    backend.processor_class.from_pretrained.assert_not_called()
    backend.model_class.from_pretrained.assert_not_called()


def test_cpu_config_and_missing_dependencies(config, backend):
    runtime = replace(config.runtime, device="cpu", dtype="float32")
    backend.torch.device.return_value = SimpleNamespace(type="cpu", index=None)
    adapter = QwenAdapter(config.qwen, config.generation, runtime)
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


def test_rejects_wrong_model(config, backend):
    with pytest.raises(ValueError, match="QwenAdapter requires"):
        QwenAdapter(config.internvl, config.generation, config.runtime)
    backend.importer.assert_not_called()


def test_smoke_requires_explicit_opt_in(backend, tmp_path):
    main = runpy.run_path(str(ROOT / "scripts/slurm/smoke_qwen.py"))["main"]
    with pytest.raises(SystemExit) as error:
        main(["--image", str(tmp_path / "missing.png"), "--question", "What?"])
    assert error.value.code == 2
    backend.importer.assert_not_called()


@pytest.mark.parametrize("answer", ["North", ""])
def test_smoke_reports_or_rejects_empty_output_and_closes(
    monkeypatch, tmp_path, answer, capsys
):
    main = runpy.run_path(str(ROOT / "scripts/slurm/smoke_qwen.py"))["main"]
    adapter = Mock()
    adapter.generate.return_value = ModelOutput(raw_answer=answer)
    monkeypatch.setitem(main.__globals__, "QwenAdapter", Mock(return_value=adapter))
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
    if answer:
        main(args)
        assert '"raw_answer": "North"' in capsys.readouterr().out
    else:
        with pytest.raises(RuntimeError, match="empty"):
            main(args)
    adapter.load.assert_called_once()
    adapter.generate.assert_called_once()
    adapter.close.assert_called_once()
