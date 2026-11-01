"""Exercise the complete loader with real MapVerse texts and temporary files."""

import ast
import csv
from pathlib import Path

import pytest

from nlp_project.data.loader import load_csv_records, load_dataset
from nlp_project.pipeline import run_pipeline


def write_csv(path, records, columns):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


@pytest.fixture
def dataset_files(tmp_path):
    fixture = Path(__file__).parent / "fixtures/mapverse-original-questions.csv"
    source_rows = load_csv_records(fixture)
    image_dir = tmp_path / "map images"
    image_dir.mkdir()
    questions = []
    variants = []
    for source_record, row in zip((22, 58), source_rows, strict=True):
        question_id = f"mapverse-row-{source_record}"
        questions.append(
            {
                "question_id": question_id,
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
        # Reuse original text as field values, not as a research perturbation.
        variants.append(
            {
                "variant_id": question_id + ":schema-check",
                "original_question_id": question_id,
                "question": row["question"],
                "reference_answer": row["correct_answer"],
                "perturbation_type": "paraphrase",
            }
        )
        (image_dir / row["image_name"]).touch()  # File lookup, not image decoding.

    questions_file = tmp_path / "questions.csv"
    variants_file = tmp_path / "variants.csv"
    write_csv(questions_file, questions, questions[0].keys())
    write_csv(variants_file, variants, variants[0].keys())
    return {
        "questions": questions_file,
        "variants": variants_file,
        "images": image_dir,
    }


@pytest.mark.parametrize("path_type", [str, Path])
def test_loads_questions_variants_and_images(dataset_files, path_type):
    questions_file = dataset_files["questions"]
    variants_file = dataset_files["variants"]
    questions_before = questions_file.read_bytes()
    variants_before = variants_file.read_bytes()

    dataset = load_dataset(
        path_type(questions_file),
        path_type(variants_file),
        path_type(dataset_files["images"]),
    )

    assert len(dataset.questions) == 2
    assert list(dataset.variants_by_question) == ["mapverse-row-22", "mapverse-row-58"]
    assert list(dataset.image_paths) == ["mapverse-row-22", "mapverse-row-58"]
    assert dataset.questions[0].reference_answer == "Southwest"
    assert dataset.questions[1].reference_answer == "4"
    for question in dataset.questions:
        assert question.requires_legend is False
        assert not question.image_path.is_absolute()
        assert (
            dataset.image_paths[question.question_id]
            == (dataset_files["images"] / question.image_path).resolve()
        )
        assert dataset.image_paths[question.question_id].is_file()
        variants = dataset.variants_by_question[question.question_id]
        assert len(variants) == 1
        assert variants[0].original_question_id == question.question_id
        assert variants[0].reference_answer == question.reference_answer
    assert questions_file.read_bytes() == questions_before
    assert variants_file.read_bytes() == variants_before


def test_loads_relative_paths(dataset_files, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = load_dataset("questions.csv", "variants.csv", "map images")
    assert len(dataset.questions) == 2
    for path in dataset.image_paths.values():
        assert path.is_absolute()


def test_keeps_originals_when_variants_file_has_only_header(dataset_files):
    path = dataset_files["variants"]
    rows = load_csv_records(path)
    write_csv(path, [], rows[0].keys())
    dataset = load_dataset(dataset_files["questions"], path, dataset_files["images"])
    assert len(dataset.questions) == 2
    assert dataset.variants_by_question == {
        "mapverse-row-22": [],
        "mapverse-row-58": [],
    }
    assert len(dataset.image_paths) == 2


def test_accepts_empty_dataset_with_valid_image_directory(dataset_files):
    for name in ("questions", "variants"):
        path = dataset_files[name]
        rows = load_csv_records(path)
        write_csv(path, [], rows[0].keys())
    dataset = load_dataset(
        dataset_files["questions"], dataset_files["variants"], dataset_files["images"]
    )
    assert dataset.questions == []
    assert dataset.variants_by_question == {}
    assert dataset.image_paths == {}


@pytest.mark.parametrize(
    "name, field, value, message",
    [
        ("questions", "requires_legend", "yes", "requires_legend"),
        ("questions", "question", "", "question"),
        ("variants", "perturbation_type", "translation", "PerturbationType"),
        ("variants", "perturbation_type", "character_noise", "noise_operation"),
    ],
)
def test_conversion_errors_include_file_and_record(
    dataset_files, name, field, value, message
):
    path = dataset_files[name]
    rows = load_csv_records(path)
    rows[1][field] = value
    write_csv(path, rows, rows[0].keys())

    with pytest.raises(ValueError) as error:
        load_dataset(
            dataset_files["questions"],
            dataset_files["variants"],
            dataset_files["images"],
        )
    assert str(path) in str(error.value)
    assert "record 2" in str(error.value)
    assert message in str(error.value)


@pytest.mark.parametrize(
    "name, field", [("questions", "question_id"), ("variants", "variant_id")]
)
def test_rejects_duplicate_ids(dataset_files, name, field):
    path = dataset_files[name]
    rows = load_csv_records(path)
    rows[1][field] = rows[0][field]
    write_csv(path, rows, rows[0].keys())
    with pytest.raises(ValueError, match=f"Duplicate {field}"):
        load_dataset(
            dataset_files["questions"],
            dataset_files["variants"],
            dataset_files["images"],
        )


def test_rejects_missing_original_reference(dataset_files):
    path = dataset_files["variants"]
    rows = load_csv_records(path)
    rows[0]["original_question_id"] += ":missing"
    write_csv(path, rows, rows[0].keys())
    with pytest.raises(ValueError, match="unknown original_question_id"):
        load_dataset(dataset_files["questions"], path, dataset_files["images"])


def test_checks_images_even_for_questions_without_variants(dataset_files):
    path = dataset_files["variants"]
    rows = load_csv_records(path)
    write_csv(path, [], rows[0].keys())
    image = dataset_files["images"] / "6.png"
    image.unlink()
    with pytest.raises(FileNotFoundError) as error:
        load_dataset(dataset_files["questions"], path, dataset_files["images"])
    assert error.value.filename == str(image)


def test_rejects_image_path_outside_directory(dataset_files):
    path = dataset_files["questions"]
    rows = load_csv_records(path)
    rows[0]["image_path"] = "../" + rows[0]["image_path"]
    write_csv(path, rows, rows[0].keys())
    with pytest.raises(ValueError, match="outside image_dir"):
        load_dataset(path, dataset_files["variants"], dataset_files["images"])


@pytest.mark.parametrize("name", ["questions", "variants"])
def test_rejects_missing_csv_file(dataset_files, name):
    path = dataset_files[name]
    path.unlink()
    with pytest.raises(FileNotFoundError) as error:
        load_dataset(
            dataset_files["questions"],
            dataset_files["variants"],
            dataset_files["images"],
        )
    assert error.value.filename == str(path)


def test_checks_image_directory_for_empty_dataset(dataset_files, tmp_path):
    for name in ("questions", "variants"):
        path = dataset_files[name]
        rows = load_csv_records(path)
        write_csv(path, [], rows[0].keys())
    with pytest.raises(FileNotFoundError):
        load_dataset(
            dataset_files["questions"], dataset_files["variants"], tmp_path / "missing"
        )
    with pytest.raises(NotADirectoryError, match="image_dir"):
        load_dataset(
            dataset_files["questions"],
            dataset_files["variants"],
            dataset_files["questions"],
        )


def test_pipeline_returns_loaded_dataset(dataset_files):
    dataset = run_pipeline(
        dataset_files["questions"], dataset_files["variants"], dataset_files["images"]
    )
    assert len(dataset.questions) == 2
    for question in dataset.questions:
        assert len(dataset.variants_by_question[question.question_id]) == 1
        assert dataset.image_paths[question.question_id].is_file()
