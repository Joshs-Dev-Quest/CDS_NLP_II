"""Exercise the inference boundary with local data and no model libraries."""

import ast
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

from nlp_project.data.loader import (
    LoadedDataset,
    load_csv_records,
    parse_original_question,
)
from nlp_project.data.schema import (
    InverseRelation,
    NoiseOperation,
    PerturbationType,
    QuestionVariant,
)
from nlp_project.models.config import load_model_config
from nlp_project.models.contracts import InferenceInput, ModelAdapter, ModelOutput
from nlp_project.models.inputs import build_inference_inputs
from nlp_project.models.prompts import build_prompt


@pytest.fixture
def dataset(tmp_path):
    rows = load_csv_records(
        Path(__file__).parent / "fixtures/mapverse-original-questions.csv"
    )
    questions = []
    paths = {}
    for index, row in enumerate(rows):
        question = parse_original_question(
            {
                "question_id": f"q{index}",
                "map_id": Path(row["image_name"]).stem,
                "image_path": row["image_name"],
                "map_type": row["map_type"].removeprefix("_").capitalize(),
                "question": row["question"],
                "reference_answer": row["correct_answer"],
                "answer_type": row["answer_type"],
                "reasoning_classes": ";".join(ast.literal_eval(row["question_type"])),
                "requires_legend": "false",  # Test-only annotation.
            }
        )
        questions.append(question)
        path = tmp_path / question.image_path
        path.write_bytes(b"placeholder, not an image")
        paths[question.question_id] = path

    # Deliberately distinct text tests routing, not perturbation semantics.
    # Include an ID collision between the original and a variant.
    variants = [
        QuestionVariant(
            variant_id="q0",
            original_question_id="q0",
            question="Test paraphrase?",
            reference_answer="reference-only-marker",
            perturbation_type=PerturbationType.PARAPHRASE,
        ),
        QuestionVariant(
            variant_id="noise:0",
            original_question_id="q0",
            question="  Test noisyy question?\n",
            reference_answer="reference-only-marker",
            perturbation_type=PerturbationType.CHARACTER_NOISE,
            noise_operation=NoiseOperation.DUPLICATION,
        ),
        QuestionVariant(
            variant_id="inverse:0",
            original_question_id="q0",
            question="Test reversed relation?",
            reference_answer="inverse-reference-only-marker",
            perturbation_type=PerturbationType.INVERSE_RELATION,
            inverse_relation=InverseRelation.NORTH_SOUTH,
        ),
    ]
    return LoadedDataset(
        questions=questions,
        # Dict order must not control output order.
        variants_by_question={"q1": [], "q0": variants},
        image_paths=paths,
    )


def test_preserves_identity_order_links_and_images(dataset):
    before = deepcopy(dataset)
    image_bytes = {key: path.read_bytes() for key, path in dataset.image_paths.items()}
    inputs = build_inference_inputs(dataset)
    assert [item.input_id for item in inputs] == [
        "original:q0",
        "variant:q0",
        "variant:noise:0",
        "variant:inverse:0",
        "original:q1",
    ]
    assert len({item.input_id for item in inputs}) == len(inputs)
    original, *variants = inputs[:4]
    assert original.variant_id is None
    assert original.perturbation_type is None
    assert original.question == dataset.questions[0].question
    for item, source in zip(variants, dataset.variants_by_question["q0"], strict=True):
        assert item.original_question_id == original.original_question_id == "q0"
        assert item.map_id == original.map_id
        assert item.image_path == original.image_path == dataset.image_paths["q0"]
        assert item.variant_id == source.variant_id
        assert item.perturbation_type == source.perturbation_type
        assert item.question == source.question
    assert inputs[-1].image_path == dataset.image_paths["q1"]
    assert build_inference_inputs(dataset) == inputs
    assert dataset == before
    assert {
        key: path.read_bytes() for key, path in dataset.image_paths.items()
    } == image_bytes


def test_empty_dataset_and_originals_without_variants(dataset):
    assert build_inference_inputs(LoadedDataset([], {}, {})) == ()
    dataset.variants_by_question = {q.question_id: [] for q in dataset.questions}
    assert len(build_inference_inputs(dataset)) == len(dataset.questions)


def test_prompt_preserves_noise_and_does_not_include_reference_answers(dataset):
    inputs = build_inference_inputs(dataset)
    prompt = build_prompt(inputs[2].question)
    assert prompt == (
        "Answer the question using the provided map. "
        "Include all requested items in lists and rankings, "
        "and indicate any ranking ties.\n\nQuestion:   Test noisyy question?\n"
    )
    for item in inputs:
        assert not hasattr(item, "reference_answer")
        assert "reference-only-marker" not in build_prompt(item.question)
        assert "character_noise" not in build_prompt(item.question)
    # Changes to ground truth must not affect adapter inputs or prompts.
    dataset.questions = [
        replace(q, reference_answer="changed") for q in dataset.questions
    ]
    dataset.variants_by_question["q0"] = [
        replace(v, reference_answer="changed")
        for v in dataset.variants_by_question["q0"]
    ]
    assert build_inference_inputs(dataset) == inputs


@pytest.mark.parametrize("question", ["", " \n", None, 42])
def test_rejects_empty_or_nontext_prompt(question):
    with pytest.raises(ValueError, match="question"):
        build_prompt(question)


@pytest.mark.parametrize("mapping", ["variants_by_question", "image_paths"])
@pytest.mark.parametrize("operation", ["remove", "extra"])
def test_rejects_incomplete_or_extra_mappings(dataset, mapping, operation):
    values = getattr(dataset, mapping)
    if operation == "remove":
        del values["q1"]
    else:
        values["unknown"] = values["q1"]
    with pytest.raises(ValueError, match="must match"):
        build_inference_inputs(dataset)


def test_rejects_misgrouped_variant(dataset):
    dataset.variants_by_question["q1"].append(dataset.variants_by_question["q0"].pop())
    with pytest.raises(ValueError, match="wrong original"):
        build_inference_inputs(dataset)


@pytest.mark.parametrize("kind", ["original", "variant"])
def test_rejects_duplicate_ids_within_namespace(dataset, kind):
    if kind == "original":
        dataset.questions.append(dataset.questions[0])
    else:
        dataset.variants_by_question["q0"].append(dataset.variants_by_question["q0"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        build_inference_inputs(dataset)


def test_input_rejects_relative_images_and_inconsistent_variant_metadata(dataset):
    original, variant = build_inference_inputs(dataset)[:2]
    for changes in (
        {"image_path": Path("relative.png")},
        {"perturbation_type": PerturbationType.PARAPHRASE},
        {"variant_id": "v"},
    ):
        with pytest.raises(ValueError):
            replace(original, **changes)
    with pytest.raises(ValueError):
        replace(variant, variant_id="")


@pytest.mark.parametrize("answer", ["", " \n", "  A, B.\n"])
def test_output_preserves_raw_text_including_missing_answers(answer):
    output = ModelOutput(raw_answer=answer)
    assert output.raw_answer == answer
    assert output.generated_tokens is None
    assert output.hit_token_limit is None


@pytest.mark.parametrize(
    "fields,error",
    [
        ({"raw_answer": None}, TypeError),
        ({"generated_tokens": -1}, ValueError),
        ({"generated_tokens": True}, ValueError),
        ({"hit_token_limit": "false"}, ValueError),
    ],
)
def test_rejects_ambiguous_output_metadata(fields, error):
    with pytest.raises(error):
        ModelOutput(**{"raw_answer": "answer", **fields})


def test_fake_adapter_can_use_shared_contract(dataset):
    class FakeAdapter:
        config = load_model_config(
            Path(__file__).resolve().parents[1] / "configs/models.toml"
        ).qwen

        def __init__(self):
            self.loaded = False
            self.prompts = []

        def load(self) -> None:
            self.loaded = True

        def generate(self, request: InferenceInput) -> ModelOutput:
            assert self.loaded
            self.prompts.append(build_prompt(request.question))
            return ModelOutput(raw_answer="fake answer", generated_tokens=2)

        def close(self) -> None:
            self.loaded = False

    fake = FakeAdapter()
    adapter: ModelAdapter = fake
    inputs = build_inference_inputs(dataset)
    assert not fake.loaded
    adapter.load()
    try:
        outputs = [adapter.generate(item) for item in inputs]
    finally:
        adapter.close()
    assert len(outputs) == len(inputs)
    assert fake.prompts == [build_prompt(item.question) for item in inputs]
    assert not fake.loaded


def test_contract_imports_do_not_import_model_libraries():
    # A fresh process avoids depending on pytest's already-imported modules.
    code = """
import sys
class BlockModelLibraries:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "torchvision", "transformers", "huggingface_hub", "PIL"}:
            raise AssertionError("unexpected inference dependency: " + fullname)
sys.meta_path.insert(0, BlockModelLibraries())
from nlp_project.models.contracts import ModelAdapter, ModelOutput
from nlp_project.models.inputs import build_inference_inputs
from nlp_project.models.prompts import build_prompt
from nlp_project.models.qwen import QwenAdapter
from nlp_project.models.internvl import InternVLAdapter
"""
    subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
