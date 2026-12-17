"""Prepare a representative pilot and summarize saved results using stdlib only."""

from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import mean, median

from nlp_project.data.completeness import validate_main_dataset
from nlp_project.data.loader import load_dataset
from nlp_project.data.schema import AnswerType, MapType, ReasoningClass
from nlp_project.models.config import load_model_config
from nlp_project.models.inputs import build_inference_inputs


def _json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stratum(record):
    return (record["map_type"], record["answer_type"], record["condition"])


def _features(question, records):
    return (
        {("stratum", *_stratum(record)) for record in records}
        | {("reasoning", label.value) for label in question.reasoning_classes}
        | {("legend", question.requires_legend)}
    )


def _write_csv(path, records, columns):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def prepare_pilot(
    *,
    questions_csv,
    variants_csv,
    image_dir,
    config_path,
    output_dir,
    max_originals=18,
    per_map_type=3,
    long_question_ids=(),
):
    """Select real supplied inputs; never synthesize research data or open images."""
    if type(max_originals) is not int or max_originals < 3:
        raise ValueError("max_originals must be at least 3")
    if type(per_map_type) is not int or per_map_type < 1:
        raise ValueError("per_map_type must be positive")
    config = load_model_config(config_path)
    dataset = load_dataset(questions_csv, variants_csv, image_dir)
    questions = {q.question_id: q for q in dataset.questions}
    if set(q.map_type for q in questions.values()) != set(MapType):
        raise ValueError("pilot candidate pool must include all three map types")
    long_ids = set(long_question_ids)
    if not long_ids <= questions.keys():
        raise ValueError("unknown long-question ID")
    for answer_type in (AnswerType.LISTING, AnswerType.RANKING):
        candidates = [q for q in questions.values() if q.answer_type == answer_type]
        if not candidates:
            raise ValueError(f"pilot requires {answer_type.value} candidates")
        longest = sorted(
            candidates, key=lambda q: (-len(q.reference_answer), q.question_id)
        )[0]
        long_ids.add(longest.question_id)
    if any(
        questions[key].answer_type not in (AnswerType.LISTING, AnswerType.RANKING)
        for key in long_ids
    ):
        raise ValueError("explicit long-question IDs must be listings or rankings")
    records = []
    for item in build_inference_inputs(dataset):
        original = questions[item.original_question_id]
        records.append(
            {
                "input_id": item.input_id,
                "map_id": item.map_id,
                "question_sha256": hashlib.sha256(
                    item.question.encode("utf-8")
                ).hexdigest(),
                "original_question_id": original.question_id,
                "map_type": original.map_type.value,
                "answer_type": original.answer_type.value,
                "condition": item.perturbation_type.value
                if item.perturbation_type
                else "original",
                "long_case": original.question_id in long_ids,
            }
        )
    groups = {
        key: [r for r in records if r["original_question_id"] == key]
        for key in questions
    }
    features = {key: _features(q, groups[key]) for key, q in questions.items()}
    all_features = set().union(*features.values())
    selected = set(long_ids)

    def choose(candidates):
        covered = set().union(*(features[key] for key in selected))
        return sorted(candidates, key=lambda key: (-len(features[key] - covered), key))[
            0
        ]

    # Reserve representative map coverage before filling remaining feature gaps.
    for kind in MapType:
        while sum(questions[key].map_type == kind for key in selected) < per_map_type:
            candidates = [
                key
                for key, q in questions.items()
                if q.map_type == kind and key not in selected
            ]
            if not candidates:
                break
            selected.add(choose(candidates))
    if len(selected) > max_originals:
        raise ValueError("max_originals is too small for long cases and per-map quotas")
    while len(selected) < min(max_originals, len(questions)):
        candidates = questions.keys() - selected
        key = choose(candidates)
        covered = set().union(*(features[item] for item in selected))
        if features[key] <= covered:
            break
        selected.add(key)
    selected_records = [r for r in records if r["original_question_id"] in selected]
    covered = set().union(*(features[key] for key in selected))
    try:
        validate_main_dataset(dataset)
        main_complete = True
    except ValueError:
        main_complete = False
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    originals = []
    variants = []
    for q in dataset.questions:
        if q.question_id not in selected:
            continue
        record = asdict(q)
        record.update(
            image_path=str(q.image_path),
            map_type=q.map_type.value,
            answer_type=q.answer_type.value,
            reasoning_classes=";".join(
                sorted(label.value for label in q.reasoning_classes)
            ),
            requires_legend=str(q.requires_legend).lower(),
        )
        originals.append(record)
        for variant in dataset.variants_by_question[q.question_id]:
            variants.append(
                {
                    key: value.value if hasattr(value, "value") else value
                    for key, value in asdict(variant).items()
                }
            )
    _write_csv(destination / "questions.csv", originals, originals[0].keys())
    _write_csv(
        destination / "variants.csv",
        variants,
        (
            "variant_id",
            "original_question_id",
            "question",
            "reference_answer",
            "perturbation_type",
            "noise_operation",
            "inverse_relation",
        ),
    )
    shutil.copyfile(config_path, destination / "models.toml")
    plan = {
        "schema_version": 1,
        "image_dir": str(Path(image_dir).resolve()),
        "max_originals": max_originals,
        "per_map_type": per_map_type,
        "selected_originals": [
            q.question_id for q in dataset.questions if q.question_id in selected
        ],
        "long_question_ids": sorted(long_ids),
        "inputs": selected_records,
        "target_input_count": len(records),
        "target_is_main_complete": main_complete,
        "target_strata": [
            dict(map_type=key[0], answer_type=key[1], condition=key[2], count=count)
            for key, count in sorted(Counter(_stratum(r) for r in records).items())
        ],
        "uncovered_features": sorted(
            [list(f) for f in all_features - covered], key=str
        ),
        "missing_reasoning_classes": sorted(
            {label.value for label in ReasoningClass}
            - {label.value for q in questions.values() for label in q.reasoning_classes}
        ),
        "long_cases": [
            {
                "question_id": key,
                "answer_type": questions[key].answer_type.value,
                "reference_characters": len(questions[key].reference_answer),
            }
            for key in sorted(long_ids)
        ],
        "model_ids": [config.qwen.model_id, config.internvl.model_id],
        "files_sha256": {
            name: _sha(destination / name)
            for name in ("questions.csv", "variants.csv", "models.toml")
        },
        "notes": [
            "Reference character length is a selection proxy, not a model token count.",
            "Verify longest observed MapVerse cases and reviewer approvals manually.",
            "Runtime projection targets the supplied candidate pool, which may not be the final main dataset.",
        ],
    }
    _json(destination / "plan.json", plan)
    return plan


def load_pilot(directory):
    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    if plan.get("schema_version") != 1:
        raise ValueError("unsupported pilot plan schema")
    for name in ("questions.csv", "variants.csv", "models.toml"):
        if _sha(directory / name) != plan["files_sha256"][name]:
            raise ValueError(f"prepared pilot file changed: {name}")
    return plan


def _stats(values):
    if not values:
        return {
            "count": 0,
            "total": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "max": None,
        }
    values = sorted(values)
    position = (len(values) - 1) * 0.95
    lower = math.floor(position)
    p95 = values[lower] + (values[math.ceil(position)] - values[lower]) * (
        position - lower
    )
    return {
        "count": len(values),
        "total": sum(values),
        "mean": mean(values),
        "median": median(values),
        "p95": p95,
        "max": max(values),
    }


def generate_pilot_report(
    *, pilot_dir, run_dir, output_dir, review_csv=None, safety_factor=1.25
):
    """Describe observed rows and project stratified runtime, never certify automatically."""
    if not math.isfinite(safety_factor) or safety_factor < 1:
        raise ValueError("safety_factor must be finite and at least 1")
    plan = load_pilot(pilot_dir)
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 2:
        raise ValueError("report requires run metadata schema version 2")
    if metadata.get("execution_mode") != "pilot" or metadata.get("status") not in {
        "complete",
        "complete_with_errors",
        "failed",
        "interrupted",
    }:
        raise ValueError("report requires a finalized pilot run")
    configuration = json.loads(
        (run_dir / "configuration.json").read_text(encoding="utf-8")
    )
    config = load_model_config(Path(pilot_dir) / "models.toml")
    for name in ("generation", "runtime"):
        if (
            metadata[name] != asdict(getattr(config, name))
            or configuration[name] != metadata[name]
        ):
            raise ValueError(f"pilot run {name} differs from prepared configuration")
    if configuration["prompt_instruction"] != metadata["prompt_instruction"]:
        raise ValueError("run prompt snapshot differs from metadata")
    inputs = {record["input_id"]: record for record in plan["inputs"]}
    models = {model["model_id"]: model for model in metadata["models"]}
    if not models.keys() <= set(plan["model_ids"]):
        raise ValueError("unexpected model in pilot run")
    for model in models.values():
        expected = (
            config.qwen
            if model["model_id"] == config.qwen.model_id
            else config.internvl
        )
        if model["revision"] != expected.revision or model["preprocessing"] != asdict(
            expected.preprocessing
        ):
            raise ValueError("pilot run model differs from prepared configuration")
    rows = []
    seen = set()
    for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["model_id"], row["input_id"])
        if (
            key in seen
            or row["input_id"] not in inputs
            or row["model_id"] not in models
        ):
            raise ValueError("duplicate or unknown pilot result")
        if row["model_revision"] != models[row["model_id"]]["revision"]:
            raise ValueError("pilot result revision differs from metadata")
        expected_input = inputs[row["input_id"]]
        if (
            row["original_question_id"] != expected_input["original_question_id"]
            or row["map_id"] != expected_input["map_id"]
            or hashlib.sha256(row["question"].encode("utf-8")).hexdigest()
            != expected_input["question_sha256"]
        ):
            raise ValueError(
                "pilot result text or identifiers differ from prepared inputs"
            )
        if row["status"] not in {"success", "missing", "error"}:
            raise ValueError("invalid pilot result status")
        if (
            row["hit_token_limit"] is not None
            and type(row["hit_token_limit"]) is not bool
        ):
            raise ValueError("invalid token-limit flag")
        if row["status"] == "success" and (
            not isinstance(row["raw_answer"], str) or not row["raw_answer"].strip()
        ):
            raise ValueError("successful row has no answer")
        duration = row["duration_seconds"]
        if (
            type(duration) not in (int, float)
            or not math.isfinite(duration)
            or duration < 0
        ):
            raise ValueError("invalid result duration")
        seen.add(key)
        rows.append(row)
    if len(rows) != metadata["result_count"]:
        raise ValueError("result count differs from metadata")
    if any(
        sum(row["model_id"] == key for row in rows) != model["result_count"]
        for key, model in models.items()
    ):
        raise ValueError("per-model result count differs from metadata")
    reviews = {}
    if review_csv is not None:
        with Path(review_csv).open(encoding="utf-8", newline="") as stream:
            for review in csv.DictReader(stream):
                key = (review["model_id"], review["input_id"])
                if key in reviews or key not in seen:
                    raise ValueError("duplicate or unknown review")
                actual = next(
                    row for row in rows if (row["model_id"], row["input_id"]) == key
                )
                if review.get("raw_answer") != (actual["raw_answer"] or ""):
                    raise ValueError("review answer differs from saved model output")
                value = review["complete"].strip().lower()
                if value not in {"", "true", "false"}:
                    raise ValueError("review complete must be true, false, or blank")
                reviews[key] = value
    summaries = []
    review_template = []
    limit = config.generation.max_new_tokens
    for model_id in plan["model_ids"]:
        observed = [row for row in rows if row["model_id"] == model_id]
        success = [row for row in observed if row["status"] == "success"]
        known_tokens = [
            row["generated_tokens"]
            for row in observed
            if row["generated_tokens"] is not None
        ]
        if any(type(n) is not int or n < 0 for n in known_tokens):
            raise ValueError("invalid generated token count")
        hits = sum(
            row["hit_token_limit"] is True
            or (
                row["generated_tokens"] is not None and row["generated_tokens"] >= limit
            )
            for row in observed
        )
        unknown = sum(
            row["hit_token_limit"] is None or row["generated_tokens"] is None
            for row in observed
            if row["status"] != "error"
        )
        missing_rows = len(inputs) - len(observed)
        long_rows = [row for row in observed if inputs[row["input_id"]]["long_case"]]
        for row in long_rows:
            review_template.append(
                {
                    "model_id": model_id,
                    "input_id": row["input_id"],
                    "raw_answer": row["raw_answer"],
                    "complete": reviews.get((model_id, row["input_id"]), ""),
                }
            )
        review_pending = sum(
            reviews.get((model_id, row["input_id"])) != "true" for row in long_rows
        )
        review_failed = sum(
            reviews.get((model_id, row["input_id"])) == "false" for row in long_rows
        )
        errors = sum(row["status"] == "error" for row in observed)
        missing = sum(row["status"] == "missing" for row in observed)
        suggestion = max(
            limit * 2 if hits else limit,
            math.ceil(max(known_tokens, default=0) * safety_factor / 64) * 64,
        )
        calibration = (
            "needs_higher_limit"
            if hits
            else "incomplete_evidence"
            if missing_rows
            or errors
            or missing
            or unknown
            or models.get(model_id, {}).get("status") != "complete"
            else "long_answer_incomplete"
            if review_failed
            else "needs_margin_rerun"
            if suggestion > limit
            else "needs_long_answer_review"
            if review_pending
            else "ready_for_manual_config_update"
        )
        groups = defaultdict(list)
        for row in success:
            groups[_stratum(inputs[row["input_id"]])].append(row["duration_seconds"])
        missing_strata = [
            target for target in plan["target_strata"] if _stratum(target) not in groups
        ]
        load_seconds = models.get(model_id, {}).get("load_seconds")
        if load_seconds is not None and (
            type(load_seconds) not in (int, float)
            or not math.isfinite(load_seconds)
            or load_seconds < 0
        ):
            raise ValueError("invalid model load time")
        estimate = None
        if (
            not missing_strata
            and calibration
            in {"needs_long_answer_review", "ready_for_manual_config_update"}
            and load_seconds is not None
        ):
            estimate = load_seconds + sum(
                mean(groups[_stratum(target)]) * target["count"]
                for target in plan["target_strata"]
            )
        summaries.append(
            {
                "model_id": model_id,
                "revision": models.get(model_id, {}).get("revision"),
                "result_count": len(observed),
                "unrecorded_inputs": missing_rows,
                "error_count": errors,
                "missing_count": missing,
                "token_limit_hits": hits,
                "unknown_token_observations": unknown,
                "generated_tokens": _stats(known_tokens),
                "all_attempt_seconds": _stats(
                    [r["duration_seconds"] for r in observed]
                ),
                "successful_generation_seconds": _stats(
                    [r["duration_seconds"] for r in success]
                ),
                "load_seconds": load_seconds,
                "measured_model_seconds": models.get(model_id, {}).get(
                    "runtime_seconds"
                ),
                "target_input_count": plan["target_input_count"],
                "projected_seconds": estimate,
                "missing_runtime_strata": missing_strata,
                "calibration_status": calibration,
                "long_reviews_pending": review_pending,
                "long_reviews_failed": review_failed,
                "candidate_max_new_tokens": suggestion,
                "runtime_strata": [
                    {
                        "map_type": key[0],
                        "answer_type": key[1],
                        "condition": key[2],
                        "seconds": _stats(value),
                    }
                    for key, value in sorted(groups.items())
                ],
            }
        )
    total = (
        sum(model["projected_seconds"] for model in summaries)
        if all(model["projected_seconds"] is not None for model in summaries)
        else None
    )
    report = {
        "schema_version": 1,
        "pilot_run": str(run_dir.resolve()),
        "target_is_main_complete": plan["target_is_main_complete"],
        "uncovered_features": plan["uncovered_features"],
        "missing_reasoning_classes": plan["missing_reasoning_classes"],
        "output_limit_provisional": config.generation.output_limit_provisional,
        "tested_max_new_tokens": limit,
        "long_cases": plan["long_cases"],
        "source_sha256": {
            "plan": _sha(Path(pilot_dir) / "plan.json"),
            "metadata": _sha(run_dir / "metadata.json"),
            "results": _sha(run_dir / "results.jsonl"),
        },
        "run_provenance": {
            key: metadata.get(key)
            for key in (
                "git_revision",
                "git_dirty",
                "slurm_job_id",
                "input_sha256",
                "prompt_version",
                "prompt_sha256",
                "runtime",
                "generation",
            )
        },
        "safety_factor": safety_factor,
        "models": summaries,
        "sequential_projected_seconds": total,
        "ready_for_manual_config_update": all(
            model["calibration_status"] == "ready_for_manual_config_update"
            for model in summaries
        )
        and not plan["missing_reasoning_classes"]
        and not plan["uncovered_features"],
        "notes": [
            "Projection = one model load + sum(target stratum count * successful pilot mean).",
            "Warm-up, image variability, I/O, cleanup, scheduling, and tracking overhead can change wall time; no confidence interval is claimed.",
            "Reference lengths and token-limit flags do not prove semantic completeness. Review long outputs against the actual maps and expected complete lists/rankings.",
            "Candidate limits are suggestions only; rerun after changing them. This report never clears the provisional flag.",
        ],
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    _json(destination / "report.json", report)
    _write_csv(
        destination / "long-answer-review.csv",
        review_template,
        ("model_id", "input_id", "raw_answer", "complete"),
    )
    lines = [
        "# Calibration and runtime pilot",
        "",
        f"Tested output limit: {limit} tokens. Provisional: {report['output_limit_provisional']}.",
        "",
        f"Target inputs per model: {plan['target_input_count']}. Structurally complete main target: {plan['target_is_main_complete']}.",
        "",
        f"Ready for manual configuration review: {report['ready_for_manual_config_update']}. Missing reasoning classes: {plan['missing_reasoning_classes']}. Uncovered features: {plan['uncovered_features']}.",
        "",
        "| Model | Rows | Errors | Missing | Limit hits | Calibration | Projected seconds |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for model in summaries:
        lines.append(
            f"| {model['model_id']} | {model['result_count']} | {model['error_count']} | {model['missing_count']} | {model['token_limit_hits']} | {model['calibration_status']} | {model['projected_seconds']} |"
        )
    lines += [
        "",
        "## Timing and token observations",
        "",
        "| Model | Load seconds | Mean answer seconds | P95 answer seconds | Maximum generated tokens | Candidate limit | Unrecorded inputs | Missing runtime strata |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in summaries:
        lines.append(
            f"| {model['model_id']} | {model['load_seconds']} | {model['successful_generation_seconds']['mean']} | {model['successful_generation_seconds']['p95']} | {model['generated_tokens']['max']} | {model['candidate_max_new_tokens']} | {model['unrecorded_inputs']} | {len(model['missing_runtime_strata'])} |"
        )
    lines += ["", "## Interpretation", ""] + [f"- {note}" for note in report["notes"]]
    (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
