"""Robustness and format metrics over finalized saved inference results."""

from collections import defaultdict
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path

from nlp_project.data.loader import (
    load_csv_records,
    parse_original_question,
    parse_question_variant,
    group_variants_by_question,
)
from .formats import parse_answer, score_answer, equivariant
from .original_accuracy import evaluate_original_accuracy, _sha, _save, _log_evaluation
from nlp_project.run_inputs import evaluation_paths
from .statistics_report import (
    settings_for_run,
    calculate_statistics,
    add_statistics_metrics,
    render_statistics,
)

VERSION = "structured-comparison-v2"
ARTIFACTS = (
    "metrics.json",
    "answers.jsonl",
    "groups.jsonl",
    "statistics.json",
    "statistics.html",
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


def publish_metrics(run_dir, evaluation, *, tracking_uri=None):
    """Publish already computed reports after the base run was uploaded."""
    output = Path(evaluation["output_dir"])
    report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    result = _log_evaluation(
        Path(run_dir),
        output,
        report,
        tracking_uri,
        namespace="metrics",
        artifacts=ARTIFACTS if "statistics" in report else ARTIFACTS[:3],
        upload_base=False,
    )
    _save(output / "tracking.json", result)
    return result


def mean(values):
    return sum(values) / len(values) if values else None


def evaluate_metrics(
    *,
    run_dir,
    questions_csv=None,
    variants_csv=None,
    log_mlflow=False,
    tracking_uri=None,
    statistics_enabled=None,
    statistics_seed=None,
):
    directory = Path(run_dir)
    questions_csv, variants_csv = evaluation_paths(
        directory, questions_csv, variants_csv
    )
    questions = [
        parse_original_question(row) for row in load_csv_records(questions_csv)
    ]
    variants = [parse_question_variant(row) for row in load_csv_records(variants_csv)]
    groups = group_variants_by_question(questions, variants)
    settings = settings_for_run(directory, statistics_enabled, statistics_seed)
    metadata = json.loads((directory / "metadata.json").read_text())
    smoke = metadata["execution_mode"] == "smoke"
    if smoke:
        questions = questions[:1]
        groups = {q.question_id: [] for q in questions}
    manifest = {}
    for q in questions:
        manifest[f"original:{q.question_id}"] = (q, None)
        for v in groups[q.question_id]:
            manifest[f"variant:{v.variant_id}"] = (q, v)
    rows = {}
    for line in (directory / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["input_id"] not in manifest:
            raise ValueError(
                f"result input absent from prepared dataset: {row['input_id']}"
            )
        q, v = manifest[row["input_id"]]
        if (
            row["original_question_id"] != q.question_id
            or row["map_id"] != q.map_id
            or row["question"] != (v.question if v else q.question)
            or row["variant_id"] != (v.variant_id if v else None)
            or row["perturbation_type"] != (v.perturbation_type if v else None)
        ):
            raise ValueError(f"result differs from prepared input: {row['input_id']}")
        if row["status"] not in {"success", "error", "missing"} or (
            row["raw_answer"] is not None and not isinstance(row["raw_answer"], str)
        ):
            raise ValueError("invalid answer/status")
        rows[row["model_id"], row["input_id"]] = row
    if metadata["input_count"] != len(manifest):
        raise ValueError("prepared input count differs from run metadata")
    # Existing validation covers finalization, model revisions, duplicates and counts.
    base = evaluate_original_accuracy(run_dir=directory, questions_csv=questions_csv)
    summaries, details, group_details = [], [], []
    for model in base["models"]:
        model_id = model["model_id"]
        evaluated = {}
        formats = defaultdict(list)
        for input_id, (q, v) in manifest.items():
            row = rows.get((model_id, input_id))
            raw = row["raw_answer"] if row else None
            reference = v.reference_answer if v else q.reference_answer
            parsed, scores = score_answer(
                raw,
                reference,
                q.answer_type,
                success=bool(row and row["status"] == "success"),
            )
            row_success = bool(row and row["status"] == "success")
            no_data = is_no_data(raw)
            usable = parsed is not None and row_success and not no_data
            result = dict(
                no_data=no_data,
                model_id=model_id,
                input_id=input_id,
                original_question_id=q.question_id,
                answer_type=q.answer_type.value,
                raw_answer=raw,
                normalized_answer=parsed,
                reference_answer=reference,
                normalized_reference=parse_answer(reference, q.answer_type),
                status=row["status"] if row else "unrecorded",
                needs_review=bool(
                    row and row["status"] == "success" and raw and parsed is None
                ),
                usable=usable,
                **scores,
            )
            evaluated[input_id] = result
            details.append(result)
            for key, value in scores.items():
                formats[key].append(value)
        stable_correct, unstable_correct, originals = [], [], []
        invariance = {"paraphrase": [], "noise": []}
        incomplete = {"paraphrase": 0, "noise": 0}
        inv_equiv, inv_correct = [], []
        for q in questions:
            original = evaluated[f"original:{q.question_id}"]
            originals.append(original["exact_match"])
            for label, condition in (
                ("paraphrase", "paraphrase"),
                ("noise", "character_noise"),
            ):
                if smoke:
                    continue
                selected = [
                    v for v in groups[q.question_id] if v.perturbation_type == condition
                ]
                complete = len(selected) == 3
                if label == "noise":
                    complete = complete and {v.noise_operation for v in selected} == {
                        "deletion",
                        "duplication",
                        "transposition",
                    }
                incomplete[label] += int(not complete)
                stable = (
                    complete
                    and original["usable"]
                    and all(
                        evaluated[f"variant:{v.variant_id}"]["usable"]
                        and evaluated[f"variant:{v.variant_id}"]["normalized_answer"]
                        == original["normalized_answer"]
                        for v in selected
                    )
                )
                invariance[label].append(int(stable))
                group_details.append(
                    dict(
                        model_id=model_id,
                        original_question_id=q.question_id,
                        condition=label,
                        complete=complete,
                        stable=bool(stable),
                    )
                )
                if label == "paraphrase":
                    (stable_correct if stable else unstable_correct).append(
                        original["exact_match"]
                    )
            for v in groups[q.question_id]:
                if v.perturbation_type != "inverse_relation":
                    continue
                inverse = evaluated[f"variant:{v.variant_id}"]
                equivalent = bool(
                    original["usable"]
                    and inverse["usable"]
                    and equivariant(
                        original["normalized_answer"],
                        inverse["normalized_answer"],
                        v.inverse_relation,
                    )
                )
                correct = bool(original["exact_match"] and inverse["exact_match"])
                inv_equiv.append(int(equivalent))
                inv_correct.append(int(correct))
                group_details.append(
                    dict(
                        model_id=model_id,
                        original_question_id=q.question_id,
                        variant_id=v.variant_id,
                        condition="inverse_relation",
                        relation=v.inverse_relation.value,
                        equivariant=equivalent,
                        both_correct=correct,
                    )
                )
        model.update(
            original_accuracy=mean(originals),
            original_correct_count=sum(originals),
            stable_original_accuracy=mean(stable_correct),
            unstable_original_accuracy=mean(unstable_correct),
            stable_original_count=len(stable_correct),
            unstable_original_count=len(unstable_correct),
            inverse_equivariance_rate=mean(inv_equiv),
            inverse_both_correct_rate=mean(inv_correct),
            inverse_pair_count=len(inv_equiv),
            review_count=sum(r["needs_review"] for r in evaluated.values()),
            no_data_count=sum(1 for r in evaluated.values() if r["no_data"]),
            no_data_rate=(
                sum(1 for r in evaluated.values() if r["no_data"]) / len(evaluated)
                if evaluated
                else None
            ),
        )
        for label in invariance:
            model[f"{label}_invariance_rate"] = mean(invariance[label])
            model[f"{label}_group_count"] = len(invariance[label])
            model[f"{label}_incomplete_group_count"] = incomplete[label]
        for metric in (
            "exact_match",
            "list_precision",
            "list_recall",
            "rank_wise_precision",
        ):
            model[metric] = mean(formats[metric])
            model[f"{metric}_count"] = len(formats[metric])
        summaries.append(model)
    statistics = calculate_statistics(
        settings, group_details, questions, metadata, VERSION
    )
    add_statistics_metrics(summaries, statistics)
    identity = dict(
        statistics=statistics,
        comparison=VERSION,
        questions_sha256=_sha(questions_csv),
        variants_sha256=_sha(variants_csv),
        results_sha256=_sha(directory / "results.jsonl"),
        execution_mode=metadata["execution_mode"],
        models=[(m["model_id"], m["revision"]) for m in metadata["models"]],
    )
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = directory / "evaluation" / "metrics" / digest
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).isoformat()
    if (output / "metrics.json").exists():
        stamp = json.loads((output / "metrics.json").read_text())["evaluated_at"]
    report = dict(
        identity, models=summaries, evaluation_sha256=digest, evaluated_at=stamp
    )
    _save(output / "metrics.json", report)
    statistical_report = {
        **statistics,
        "evaluation_sha256": digest,
        "inputs": {
            key: identity[key]
            for key in ("questions_sha256", "variants_sha256", "results_sha256")
        },
    }
    _save(output / "statistics.json", statistical_report)
    temporary = output / "statistics.html.tmp"
    temporary.write_text(render_statistics(statistical_report), encoding="utf-8")
    temporary.replace(output / "statistics.html")
    for name, records in (("answers.jsonl", details), ("groups.jsonl", group_details)):
        temp = output / (name + ".tmp")
        temp.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
            encoding="utf-8",
        )
        temp.replace(output / name)
    tracking = {"status": "disabled"}
    if log_mlflow:
        tracking = _log_evaluation(
            directory,
            output,
            report,
            tracking_uri,
            namespace="metrics",
            artifacts=ARTIFACTS if "statistics" in report else ARTIFACTS[:3],
        )
        _save(output / "tracking.json", tracking)
    return dict(
        output_dir=str(output),
        models=summaries,
        statistics={key: value for key, value in statistics.items() if key != "pairs"},
        tracking=tracking,
    )
