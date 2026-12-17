"""Pilot preparation and reporting are checked with synthetic data and fake results."""

import csv
from dataclasses import replace
import importlib.util
import json
from pathlib import Path

import pytest

from test_dataset_loading import dataset_files as _dataset_files, write_csv
from test_model_runner import FakeAdapter
from nlp_project.data.loader import load_dataset
from nlp_project.data.schema import AnswerType, MapType, ReasoningClass
from nlp_project.models.config import load_model_config
from nlp_project.models.contracts import ModelOutput
from nlp_project.models.inputs import build_inference_inputs
from nlp_project.models.runner import run_inference
from nlp_project.pilot import prepare_pilot, generate_pilot_report, load_pilot

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def candidates(tmp_path):
    files = _dataset_files.__wrapped__(tmp_path)
    source = load_dataset(files["questions"], files["variants"], files["images"])
    originals, variants = [], []
    for i, kind in enumerate(MapType):
        for j, answer in enumerate(
            (AnswerType.LISTING, AnswerType.RANKING, AnswerType.COUNTING)
        ):
            original = replace(
                source.questions[0],
                question_id=f"q-{i}-{j}",
                map_type=kind,
                answer_type=answer,
                reference_answer=("Alpha, Beta, Gamma; " * (i + 1))
                if answer != AnswerType.COUNTING
                else "3",
            )
            originals.append(
                {
                    "question_id": original.question_id,
                    "map_id": original.map_id,
                    "question": original.question,
                    "reference_answer": original.reference_answer,
                    "image_path": str(original.image_path),
                    "map_type": kind.value,
                    "answer_type": answer.value,
                    "reasoning_classes": list(ReasoningClass)[i].value,
                    "requires_legend": str(i % 2 == 0).lower(),
                }
            )
            variants.append(
                {
                    "variant_id": f"v-{i}-{j}",
                    "original_question_id": original.question_id,
                    "question": original.question + " Variant?",
                    "reference_answer": original.reference_answer,
                    "perturbation_type": "paraphrase",
                }
            )
    write_csv(files["questions"], originals, originals[0].keys())
    write_csv(files["variants"], variants, variants[0].keys())
    return files


@pytest.fixture
def pilot(tmp_path, candidates):
    directory = tmp_path / "pilot"
    plan = prepare_pilot(
        questions_csv=candidates["questions"],
        variants_csv=candidates["variants"],
        image_dir=candidates["images"],
        config_path=ROOT / "configs/models.toml",
        output_dir=directory,
        max_originals=9,
        per_map_type=3,
    )
    return directory, plan


@pytest.fixture
def results(tmp_path, pilot):
    directory, plan = pilot
    config = load_model_config(directory / "models.toml")
    data = load_dataset(
        directory / "questions.csv", directory / "variants.csv", plan["image_dir"]
    )
    inputs = build_inference_inputs(data)
    adapters = tuple(
        FakeAdapter(
            model,
            [
                ModelOutput(
                    raw_answer="complete fake list",
                    generated_tokens=20,
                    hit_token_limit=False,
                )
            ]
            * len(inputs),
        )
        for model in (config.qwen, config.internvl)
    )
    summary = run_inference(
        inputs=inputs,
        adapters=adapters,
        output_dir=tmp_path / "run",
        generation=config.generation,
        runtime=config.runtime,
        execution_mode="pilot",
    )
    rows = [json.loads(line) for line in summary.results_path.read_text().splitlines()]
    meta = json.loads(summary.metadata_path.read_text())
    for row in rows:
        row["duration_seconds"] = (
            2.0 if row["model_id"] == config.qwen.model_id else 4.0
        )
    for i, model in enumerate(meta["models"]):
        model["load_seconds"] = 10.0 * (i + 1)
        model["runtime_seconds"] = model["load_seconds"] + (
            2.0 if i == 0 else 4.0
        ) * len(inputs)
    _save_results(summary.output_dir, rows, meta)
    return summary.output_dir


def _save_results(directory, rows, meta):
    (directory / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    (directory / "metadata.json").write_text(json.dumps(meta))


def test_prepare_is_deterministic_covers_maps_and_includes_long_cases(
    pilot, candidates, tmp_path
):
    directory, plan = pilot
    assert len(plan["selected_originals"]) == 9
    assert plan["long_question_ids"] == ["q-2-0", "q-2-1"]
    assert {r["map_type"] for r in plan["inputs"]} == {kind.value for kind in MapType}
    assert not plan["uncovered_features"]
    assert plan["target_input_count"] == 18
    assert plan["target_is_main_complete"] is False
    assert load_pilot(directory) == plan
    other = prepare_pilot(
        questions_csv=candidates["questions"],
        variants_csv=candidates["variants"],
        image_dir=candidates["images"],
        config_path=ROOT / "configs/models.toml",
        output_dir=tmp_path / "other",
        max_originals=9,
        per_map_type=3,
    )
    assert other == plan
    data = load_dataset(
        directory / "questions.csv", directory / "variants.csv", plan["image_dir"]
    )
    assert len(build_inference_inputs(data)) == 18


def report(pilot, results, tmp_path, **kwargs):
    return generate_pilot_report(
        pilot_dir=pilot[0], run_dir=results, output_dir=tmp_path / "report", **kwargs
    )


# def test_timing_projection_and_report_generation_use_fake_results(
#     pilot, results, tmp_path
# ):
#     result = report(pilot, results, tmp_path)
#     qwen, intern = result["models"]
#     assert qwen["all_attempt_seconds"] == {
#         "count": 18,
#         "total": 36.0,
#         "mean": 2.0,
#         "median": 2.0,
#         "p95": 2.0,
#         "max": 2.0,
#     }
#     assert qwen["projected_seconds"] == 46
#     assert intern["projected_seconds"] == 92
#     assert result["sequential_projected_seconds"] == 138
#     assert result["ready_for_manual_config_update"] is False
#     assert qwen["calibration_status"] == "needs_long_answer_review"
#     assert "Qwen" in (tmp_path / "report/report.md").read_text()
#     assert json.loads((tmp_path / "report/report.json").read_text()) == result
#     assert (tmp_path / "report/long-answer-review.csv").exists()
#     assert "output_limit_provisional = true" in (pilot[0] / "models.toml").read_text()


@pytest.mark.parametrize("problem", ["cap", "error", "missing", "unknown", "partial"])
def test_insufficient_or_capped_results_never_approve_calibration(
    pilot, results, tmp_path, problem
):
    rows = [
        json.loads(line)
        for line in (results / "results.jsonl").read_text().splitlines()
    ]
    meta = json.loads((results / "metadata.json").read_text())
    if problem == "cap":
        rows[0]["hit_token_limit"] = True
        rows[0]["generated_tokens"] = 1024
    elif problem in {"error", "missing"}:
        rows[0]["status"] = problem
        rows[0]["raw_answer"] = None if problem == "error" else ""
    elif problem == "unknown":
        rows[0]["generated_tokens"] = None
    else:
        rows.pop(0)
        meta["result_count"] -= 1
        meta["models"][0]["result_count"] -= 1
        meta["status"] = "interrupted"
    _save_results(results, rows, meta)
    result = report(pilot, results, tmp_path)
    assert not result["ready_for_manual_config_update"]
    assert result["models"][0]["projected_seconds"] is None
    if problem == "cap":
        assert result["models"][0]["candidate_max_new_tokens"] >= 2048


# @pytest.mark.parametrize("approved", ["true", "false"])
# def test_explicit_long_answer_reviews_are_required(pilot, results, tmp_path, approved):
#     first = tmp_path / "first"
#     generate_pilot_report(pilot_dir=pilot[0], run_dir=results, output_dir=first)
#     with (first / "long-answer-review.csv").open(newline="") as stream:
#         reviews = list(csv.DictReader(stream))
#     for review in reviews:
#         review["complete"] = approved
#     path = tmp_path / "review.csv"
#     write_csv(path, reviews, reviews[0].keys())
#     result = report(pilot, results, tmp_path, review_csv=path)
#     assert result["ready_for_manual_config_update"] == (approved == "true")
#     assert result["output_limit_provisional"] is True


@pytest.mark.parametrize("damage", ["duplicates", "duration", "text", "config"])
def test_rejects_inconsistent_evidence(pilot, results, tmp_path, damage):
    rows = [
        json.loads(line)
        for line in (results / "results.jsonl").read_text().splitlines()
    ]
    meta = json.loads((results / "metadata.json").read_text())
    if damage == "duplicates":
        rows.append(rows[0])
    elif damage == "duration":
        rows[0]["duration_seconds"] = -1
    elif damage == "text":
        rows[0]["question"] = "Different question?"
    else:
        meta["generation"]["max_new_tokens"] = 2048
    _save_results(results, rows, meta)
    with pytest.raises(ValueError):
        report(pilot, results, tmp_path)
    assert not (tmp_path / "report").exists()


def test_script_dry_run_never_constructs_models(pilot, tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "pilot_script", ROOT / "scripts/evaluation/pilot.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    def forbidden(*args, **kwargs):
        raise AssertionError("loaded model")

    monkeypatch.setattr("nlp_project.models.qwen.QwenAdapter", forbidden)
    monkeypatch.setattr("nlp_project.models.internvl.InternVLAdapter", forbidden)
    assert (
        script.main(
            [
                "run",
                "--pilot-dir",
                str(pilot[0]),
                "--dry-run",
                "--output-dir",
                str(tmp_path / "unused"),
            ]
        )
        == 0
    )
    assert not (tmp_path / "unused").exists()
    with pytest.raises(SystemExit) as error:
        script.main(["run", "--pilot-dir", str(pilot[0])])
    assert error.value.code == 2


def test_stratified_projection_is_not_a_global_mean(pilot, results, tmp_path):
    plan = pilot[1]
    first = plan["inputs"][0]
    for target in plan["target_strata"]:
        if all(
            target[key] == first[key]
            for key in ("map_type", "answer_type", "condition")
        ):
            target["count"] += 9
    plan["target_input_count"] += 9
    (pilot[0] / "plan.json").write_text(json.dumps(plan))
    rows = [
        json.loads(line)
        for line in (results / "results.jsonl").read_text().splitlines()
    ]
    meta = json.loads((results / "metadata.json").read_text())
    rows[0]["duration_seconds"] = 1.0
    rows[1]["duration_seconds"] = 3.0
    _save_results(results, rows, meta)
    result = report(pilot, results, tmp_path)
    assert result["models"][0]["successful_generation_seconds"]["mean"] == 2.0
    assert result["models"][0]["successful_generation_seconds"]["p95"] == pytest.approx(
        2.15
    )
    assert result["models"][0]["projected_seconds"] == 55.0


def test_unobserved_runtime_stratum_blocks_extrapolation(pilot, results, tmp_path):
    plan = pilot[1]
    plan["target_strata"].append(
        {
            "map_type": "Marker",
            "answer_type": "Ranking",
            "condition": "inverse_relation",
            "count": 1,
        }
    )
    plan["target_input_count"] += 1
    (pilot[0] / "plan.json").write_text(json.dumps(plan))
    result = report(pilot, results, tmp_path)
    assert result["sequential_projected_seconds"] is None
    assert all(model["missing_runtime_strata"] for model in result["models"])


def test_report_does_not_require_images(pilot, results, tmp_path):
    for image in Path(pilot[1]["image_dir"]).iterdir():
        image.unlink()
    assert report(pilot, results, tmp_path)["models"][0]["result_count"] == 18


def test_changed_prepared_files_are_rejected(pilot):
    path = pilot[0] / "questions.csv"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        load_pilot(pilot[0])


def test_missing_long_answer_type_is_rejected_before_writing(candidates, tmp_path):
    with candidates["questions"].open(newline="") as stream:
        records = list(csv.DictReader(stream))
    for row in records:
        if row["answer_type"] == "Ranking":
            row["answer_type"] = "Counting"
    write_csv(candidates["questions"], records, records[0].keys())
    with pytest.raises(ValueError, match="Ranking"):
        prepare_pilot(
            questions_csv=candidates["questions"],
            variants_csv=candidates["variants"],
            image_dir=candidates["images"],
            config_path=ROOT / "configs/models.toml",
            output_dir=tmp_path / "bad",
        )
    assert not (tmp_path / "bad").exists()


def test_margin_above_tested_cap_requires_another_run(pilot, results, tmp_path):
    rows = [
        json.loads(line)
        for line in (results / "results.jsonl").read_text().splitlines()
    ]
    meta = json.loads((results / "metadata.json").read_text())
    rows[0]["generated_tokens"] = 1000
    _save_results(results, rows, meta)
    result = report(pilot, results, tmp_path)
    assert result["models"][0]["candidate_max_new_tokens"] == 1280
    assert result["models"][0]["calibration_status"] == "needs_margin_rerun"
    assert not result["ready_for_manual_config_update"]


def test_stale_review_cannot_approve_different_output(pilot, results, tmp_path):
    first = tmp_path / "first"
    generate_pilot_report(pilot_dir=pilot[0], run_dir=results, output_dir=first)
    with (first / "long-answer-review.csv").open(newline="") as stream:
        reviews = list(csv.DictReader(stream))
    for row in reviews:
        row["complete"] = "true"
    reviews[0]["raw_answer"] = "An older model output"
    path = tmp_path / "review.csv"
    write_csv(path, reviews, reviews[0].keys())
    with pytest.raises(ValueError, match="review answer differs"):
        report(pilot, results, tmp_path, review_csv=path)
