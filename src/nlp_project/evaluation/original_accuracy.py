"""Per-model original accuracy from saved results and prepared references."""

from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata

from nlp_project.data.loader import load_csv_records, parse_original_question
from nlp_project.tracking import (
    create_tracking_client,
    network_policy,
    resolve_tracking_config,
)
from nlp_project.upload import upload_results
from nlp_project.run_inputs import evaluation_paths

COMPARISON_VERSION = "normalized-exact-match-v1"
METRICS = (
    "original_accuracy",
    "original_count",
    "original_correct_count",
    "original_missing_count",
    "original_error_count",
    "original_unrecorded_count",
)

NO_DATA_SENTINELS = frozenset(
    {
        "no data",
        "no answer",
        "unknown",
        "n/a",
        "none",
        "not available",
    }
)


def is_no_data(raw):
    return isinstance(raw, str) and raw.strip().lower() in NO_DATA_SENTINELS


def normalize_answer(text: str, answer_type: str) -> str:
    """Conservative lexical normalization; never infer an answer from prose."""
    text = (
        unicodedata.normalize("NFKC", text)
        .casefold()
        .replace("\u2212", "-")
        .replace("_", " ")
    )
    tokens = re.findall(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)|\w+", text)
    normalized = " ".join(tokens)
    if answer_type == "Boolean":
        return {"true": "yes", "false": "no"}.get(normalized, normalized)
    if answer_type == "Counting" and re.fullmatch(
        r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", normalized
    ):
        number = Decimal(normalized)
        canonical = format(number, "f")
        return (
            (canonical.rstrip("0").rstrip(".") if "." in canonical else canonical)
            if number
            else "0"
        )
    return normalized


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def evaluate_original_accuracy(
    *, run_dir, questions_csv=None, log_mlflow=False, tracking_uri=None
):
    run_dir = Path(run_dir)
    (questions_csv,) = evaluation_paths(run_dir, questions_csv, require_variants=False)
    metadata_path = run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 2 or metadata.get("status") not in {
        "complete",
        "complete_with_errors",
        "failed",
        "interrupted",
    }:
        raise ValueError("original accuracy requires a finalized schema-version-2 run")
    questions = {}
    for record in load_csv_records(questions_csv):
        question = parse_original_question(record)
        if question.question_id in questions:
            raise ValueError(f"duplicate original question ID: {question.question_id}")
        questions[question.question_id] = question
    if not questions:
        raise ValueError("original questions CSV is empty")
    expected = list(questions.values())
    if metadata["execution_mode"] == "smoke":
        expected = expected[:1]
    expected_ids = {q.question_id for q in expected}
    models = metadata["models"]
    model_ids = [model["model_id"] for model in models]
    if not models or len(set(model_ids)) != len(model_ids):
        raise ValueError("invalid model manifest")
    revisions = {model["model_id"]: model["revision"] for model in models}
    observed = {}
    seen = set()
    counts = Counter()
    with (run_dir / "results.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            model_id = row["model_id"]
            pair = (model_id, row["input_id"])
            if model_id not in revisions or pair in seen:
                raise ValueError("duplicate result or unknown model")
            if row["model_revision"] != revisions[model_id]:
                raise ValueError("result model revision differs from metadata")
            seen.add(pair)
            counts[model_id] += 1
            if row["variant_id"] is not None:
                continue
            original_id = row["original_question_id"]
            if (
                original_id not in expected_ids
                or row["input_id"] != f"original:{original_id}"
            ):
                raise ValueError(
                    "original result does not match the supplied question set"
                )
            question = questions[original_id]
            if row["question"] != question.question or row["map_id"] != question.map_id:
                raise ValueError(
                    f"original text/map differs from supplied references: {original_id}"
                )
            if row["status"] not in {"success", "missing", "error"}:
                raise ValueError("invalid original result status")
            if row["raw_answer"] is not None and not isinstance(row["raw_answer"], str):
                raise ValueError("raw answer must be text or null")
            observed[(model_id, original_id)] = row
    if sum(counts.values()) != metadata["result_count"] or any(
        counts[model["model_id"]] != model["result_count"] for model in models
    ):
        raise ValueError("result counts differ from metadata")
    identity = {
        "comparison": COMPARISON_VERSION,
        "questions_sha256": _sha(questions_csv),
        "results_sha256": _sha(run_dir / "results.jsonl"),
        "model_revisions": [
            {"model_id": model["model_id"], "revision": model["revision"]}
            for model in models
        ],
        "execution_mode": metadata["execution_mode"],
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = run_dir / "evaluation" / "original_accuracy" / digest
    evaluations = []
    summaries = []
    for model_id in model_ids:
        totals = Counter()
        for question in expected:
            row = observed.get((model_id, question.question_id))
            raw = row["raw_answer"] if row is not None else None
            reference = normalize_answer(
                question.reference_answer, question.answer_type
            )
            normalized = (
                normalize_answer(raw, question.answer_type) if raw is not None else ""
            )
            if not reference:
                raise ValueError(f"empty normalized reference: {question.question_id}")
            status = row["status"] if row is not None else "unrecorded"
            if status == "success" and (not normalized or is_no_data(raw)):
                status = "missing"
            correct = (
                status == "success" and bool(normalized) and normalized == reference
            )
            totals["correct"] += int(correct)
            totals[status] += 1
            evaluations.append(
                {
                    "model_id": model_id,
                    "input_id": f"original:{question.question_id}",
                    "original_question_id": question.question_id,
                    "answer_type": question.answer_type.value,
                    "raw_answer": raw,
                    "reference_answer": question.reference_answer,
                    "normalized_answer": normalized,
                    "normalized_reference": reference,
                    "result_status": status,
                    "exact_match": correct,
                }
            )
        summaries.append(
            {
                "model_id": model_id,
                "original_accuracy": totals["correct"] / len(expected),
                "original_count": len(expected),
                "original_correct_count": totals["correct"],
                "original_missing_count": totals["missing"],
                "original_error_count": totals["error"],
                "original_unrecorded_count": totals["unrecorded"],
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "metrics.json"
    evaluated_at = datetime.now(UTC).isoformat()
    if summary_path.exists():
        evaluated_at = json.loads(summary_path.read_text(encoding="utf-8"))[
            "evaluated_at"
        ]
    report = {
        "evaluation_sha256": digest,
        "evaluated_at": evaluated_at,
        **identity,
        "models": summaries,
        "note": "Automatic normalized exact match; no semantic grading or free-text answer extraction.",
    }
    _save(summary_path, report)
    temporary = output / "originals.jsonl.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        for row in evaluations:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, output / "originals.jsonl")
    tracking = {"status": "disabled"}
    if log_mlflow:
        tracking = _log_evaluation(run_dir, output, report, tracking_uri)
        _save(output / "tracking.json", tracking)
    return {"output_dir": str(output), "models": summaries, "tracking": tracking}


def _log_evaluation(
    run_dir,
    output,
    report,
    tracking_uri,
    *,
    namespace="original_accuracy",
    artifacts=("metrics.json", "originals.jsonl"),
    upload_base=True,
):
    """Recover base IDs if necessary, then append metrics without rerunning models."""
    try:
        uploaded = (
            upload_results(run_dir, tracking_uri=tracking_uri)
            if upload_base
            else {"status": "already_uploaded"}
        )
        if uploaded["status"] == "error":
            return {
                "status": "error",
                "message": "base run upload failed",
                "errors": uploaded["errors"],
            }
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        state = metadata["tracking"]
        config = resolve_tracking_config(
            enabled=True,
            tracking_uri=tracking_uri
            if tracking_uri is not None
            else state["tracking_uri"],
            timeout_seconds=state.get("timeout_seconds", 5),
        )
        client = create_tracking_client(config)
        timestamp = int(
            datetime.fromisoformat(report["evaluated_at"]).timestamp() * 1000
        )
        publication_timestamp = int(datetime.now(UTC).timestamp() * 1000)
        with network_policy(config.timeout_seconds):
            for model in report["models"]:
                run_id = state["child_run_ids"][model["model_id"]]
                client.set_tag(
                    run_id,
                    f"{namespace}_comparison",
                    report["comparison"],
                    synchronous=True,
                )
                client.set_tag(
                    run_id,
                    f"{namespace}_evaluation_sha256",
                    report["evaluation_sha256"],
                    synchronous=True,
                )
                if namespace == "metrics" and "statistics" in report:
                    statistics = report["statistics"]
                    model_statistics = next(
                        item
                        for item in statistics["models"]
                        if item["model_id"] == model["model_id"]
                    )
                    for key, value in {
                        "status": model_statistics["status"],
                        "reasons": json.dumps(model_statistics["reasons"]),
                        "method": statistics["method_version"],
                        "analysis_role": statistics["analysis_role"],
                        "seed": str(statistics["bootstrap_seed"]),
                        "sha256": statistics.get("statistics_sha256") or "none",
                    }.items():
                        client.set_tag(
                            run_id, f"metrics_statistics_{key}", value, synchronous=True
                        )
                for metric in (
                    METRICS
                    if namespace == "original_accuracy"
                    else [key for key in model if key != "model_id"]
                ):
                    client.log_metric(
                        run_id,
                        metric,
                        model[metric] if model[metric] is not None else float("nan"),
                        # A previously cached statistical analysis can be selected
                        # again after a newer disabled/different-seed evaluation.
                        timestamp=publication_timestamp
                        if metric.startswith("stats_")
                        else timestamp,
                        step=0,
                        synchronous=True,
                    )
            artifact_path = f"evaluation/{namespace}/{report['evaluation_sha256']}"
            for name in artifacts:
                client.log_artifact(
                    state["parent_run_id"],
                    str(output / name),
                    artifact_path=artifact_path,
                )
        return {
            "status": "complete",
            "parent_run_id": state["parent_run_id"],
            "child_run_ids": state["child_run_ids"],
        }
    except Exception as error:
        return {"status": "error", "type": type(error).__name__, "message": str(error)}
