"""Robustness and format metrics over finalized saved inference results."""

from collections import defaultdict
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path

from math import log
from collections import Counter

from nlp_project.data.loader import (
    load_csv_records,
    parse_original_question,
    parse_question_variant,
    group_variants_by_question,
)
from .formats import (
    parse_answer,
    score_answer,
    equivariant,
    classify_inverse_pair,
)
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

INVARIANCE_LABELS = (("paraphrase", "paraphrase"), ("noise", "character_noise"))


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


def _condition_of(variant):
    """Stable string used to bucket no_data / exact_match diagnostics."""
    if variant is None:
        return "original"
    return variant.perturbation_type.value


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
        exact_match_by_condition = defaultdict(list)
        no_data_by_condition = defaultdict(int)
        total_by_condition = defaultdict(int)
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
                condition=_condition_of(v),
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
            condition = _condition_of(v)
            total_by_condition[condition] += 1
            no_data_by_condition[condition] += int(no_data)
            exact_match_by_condition[condition].append(scores["exact_match"])

        # ---- invariance (MET-03) and FF4 (MET-06) ----
        stable_correct, unstable_correct = [], []
        missing_original_for_ff4 = []
        originals = []
        invariance = {"paraphrase": [], "noise": []}
        invariance_complete = {"paraphrase": [], "noise": []}
        per_variant_matched = {"paraphrase": 0, "noise": 0}
        per_variant_total = {"paraphrase": 0, "noise": 0}
        incomplete = {"paraphrase": 0, "noise": 0}

        # ---- inverse pairs (MET-04) ----
        inv_scored, inv_correct = [], []
        inv_direction_pairs, inv_equiv_direction = [], []
        inv_entity_pairs, inv_equiv_entity = [], []
        inv_unsupported = 0

        comprehensive_paraphrase = []
        comprehensive_noise = []
        entropy_paraphrase = []
        entropy_noise = []

        for q in questions:
            original = evaluated[f"original:{q.question_id}"]
            originals.append(original["exact_match"])

            for label, condition in INVARIANCE_LABELS:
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

                # Per-variant diagnostic: for each prepared variant, does its
                # answer match the original's? Counts variant-level matches,
                # not question-level all-3 stability.
                for v in selected:
                    v_eval = evaluated[f"variant:{v.variant_id}"]
                    per_variant_total[label] += 1
                    if (
                        v_eval["usable"]
                        and original["usable"]
                        and v_eval["normalized_answer"] == original["normalized_answer"]
                    ):
                        per_variant_matched[label] += 1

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
                if complete:
                    invariance_complete[label].append(int(stable))

                answers_for_entropy = [original["normalized_answer"]] + [
                    (
                        evaluated[f"variant:{v.variant_id}"]["normalized_answer"]
                        if evaluated[f"variant:{v.variant_id}"]["usable"]
                        else None
                    )
                    for v in selected
                ]
                h = answer_entropy(answers_for_entropy)
                if label == "paraphrase":
                    entropy_paraphrase.append(h)
                    comprehensive_paraphrase.append(
                        comprehensive(
                            bool(original["exact_match"]),
                            [
                                bool(
                                    evaluated[f"variant:{v.variant_id}"]["exact_match"]
                                )
                                for v in selected
                            ],
                        )
                    )
                else:
                    entropy_noise.append(h)
                    comprehensive_noise.append(
                        comprehensive(
                            bool(original["exact_match"]),
                            [
                                bool(
                                    evaluated[f"variant:{v.variant_id}"]["exact_match"]
                                )
                                for v in selected
                            ],
                        )
                    )
                group_details.append(
                    dict(
                        model_id=model_id,
                        original_question_id=q.question_id,
                        condition=label,
                        complete=complete,
                        stable=bool(stable),
                    )
                )

                # FF4 (MET-06): stable-vs-unstable accuracy comparison.
                # A question whose original has no usable answer cannot be
                # classified as stable or unstable; it is counted separately
                # and excluded from both groups.
                if label == "paraphrase":
                    if not original["usable"]:
                        missing_original_for_ff4.append(q.question_id)
                    elif stable:
                        stable_correct.append(original["exact_match"])
                    else:
                        unstable_correct.append(original["exact_match"])

            for v in groups[q.question_id]:
                if v.perturbation_type != "inverse_relation":
                    continue
                inverse = evaluated[f"variant:{v.variant_id}"]
                answer_class = classify_inverse_pair(
                    original["normalized_reference"],
                    q.answer_type.value,
                    v.inverse_relation.value,
                )
                equivalent = bool(
                    original["usable"]
                    and inverse["usable"]
                    and equivariant(
                        original["normalized_answer"],
                        inverse["normalized_answer"],
                        v.inverse_relation.value,
                        answer_class=answer_class,
                        inverse_reference=inverse["normalized_reference"],
                    )
                )
                correct = bool(original["exact_match"] and inverse["exact_match"])

                if answer_class == "direction":
                    inv_direction_pairs.append(1)
                    inv_equiv_direction.append(int(equivalent))
                elif answer_class == "entity":
                    inv_entity_pairs.append(1)
                    inv_equiv_entity.append(int(equivalent))
                else:
                    inv_unsupported += 1

                if answer_class != "unsupported":
                    inv_scored.append(int(equivalent))
                    inv_correct.append(int(correct))

                group_details.append(
                    dict(
                        model_id=model_id,
                        original_question_id=q.question_id,
                        variant_id=v.variant_id,
                        condition="inverse_relation",
                        relation=v.inverse_relation.value,
                        answer_class=answer_class,
                        equivariant=equivalent,
                        both_correct=correct,
                    )
                )

        # ---- per-model summary ----
        model.update(
            original_accuracy=mean(originals),
            original_correct_count=sum(originals),
            stable_original_accuracy=mean(stable_correct),
            unstable_original_accuracy=mean(unstable_correct),
            ff4_risk_difference=(
                mean(stable_correct) - mean(unstable_correct)
                if stable_correct and unstable_correct
                else None
            ),
            stable_original_count=len(stable_correct),
            unstable_original_count=len(unstable_correct),
            missing_original_for_ff4_count=len(missing_original_for_ff4),
            inverse_equivariance_rate=mean(inv_scored),
            inverse_both_correct_rate=mean(inv_correct),
            inverse_pair_count=len(inv_scored),
            inverse_direction_pair_count=len(inv_direction_pairs),
            inverse_entity_pair_count=len(inv_entity_pairs),
            inverse_unsupported_pair_count=inv_unsupported,
            inverse_equivariance_rate_direction=mean(inv_equiv_direction),
            inverse_equivariance_rate_entity=mean(inv_equiv_entity),
            review_count=sum(r["needs_review"] for r in evaluated.values()),
            no_data_count=sum(no_data_by_condition.values()),
            no_data_rate=(
                sum(no_data_by_condition.values()) / len(evaluated)
                if evaluated
                else None
            ),
            no_data_count_original=no_data_by_condition.get("original", 0),
            no_data_rate_original=(
                no_data_by_condition["original"] / total_by_condition["original"]
                if total_by_condition.get("original")
                else None
            ),
            no_data_count_paraphrase=no_data_by_condition.get("paraphrase", 0),
            no_data_rate_paraphrase=(
                no_data_by_condition["paraphrase"] / total_by_condition["paraphrase"]
                if total_by_condition.get("paraphrase")
                else None
            ),
            no_data_count_noise=no_data_by_condition.get("character_noise", 0),
            no_data_rate_noise=(
                no_data_by_condition["character_noise"]
                / total_by_condition["character_noise"]
                if total_by_condition.get("character_noise")
                else None
            ),
            no_data_count_inverse=no_data_by_condition.get("inverse_relation", 0),
            no_data_rate_inverse=(
                no_data_by_condition["inverse_relation"]
                / total_by_condition["inverse_relation"]
                if total_by_condition.get("inverse_relation")
                else None
            ),
            comprehensive_accuracy_paraphrase=(
                sum(comprehensive_paraphrase) / len(comprehensive_paraphrase)
                if comprehensive_paraphrase
                else None
            ),
            comprehensive_accuracy_noise=(
                sum(comprehensive_noise) / len(comprehensive_noise)
                if comprehensive_noise
                else None
            ),
            comprehensive_accuracy=(
                (sum(comprehensive_paraphrase) + sum(comprehensive_noise))
                / (len(comprehensive_paraphrase) + len(comprehensive_noise))
                if (comprehensive_paraphrase or comprehensive_noise)
                else None
            ),
            answer_entropy_paraphrase=(
                mean([h for h in entropy_paraphrase if h is not None])
                if any(h is not None for h in entropy_paraphrase)
                else None
            ),
            answer_entropy_noise=(
                mean([h for h in entropy_noise if h is not None])
                if any(h is not None for h in entropy_noise)
                else None
            ),
            stability_score_paraphrase=(
                1.0 - mean([h for h in entropy_paraphrase if h is not None])
                if any(h is not None for h in entropy_paraphrase)
                else None
            ),
            stability_score_noise=(
                1.0 - mean([h for h in entropy_noise if h is not None])
                if any(h is not None for h in entropy_noise)
                else None
            ),
        )

        for label in invariance:
            model[f"{label}_invariance_rate"] = mean(invariance[label])
            model[f"{label}_group_count"] = len(invariance[label])
            model[f"{label}_incomplete_group_count"] = incomplete[label]
            model[f"{label}_invariance_rate_complete_only"] = mean(
                invariance_complete[label]
            )
            model[f"{label}_complete_group_count"] = len(invariance_complete[label])
            model[f"{label}_per_variant_match_rate"] = (
                per_variant_matched[label] / per_variant_total[label]
                if per_variant_total[label]
                else None
            )
            model[f"{label}_per_variant_total"] = per_variant_total[label]

        for metric in (
            "exact_match",
            "list_precision",
            "list_recall",
            "rank_wise_precision",
        ):
            model[metric] = mean(formats[metric])
            model[f"{metric}_count"] = len(formats[metric])

        model["exact_match_originals"] = mean(exact_match_by_condition["original"])
        model["exact_match_paraphrase"] = mean(
            exact_match_by_condition.get("paraphrase", [])
        )
        model["exact_match_noise"] = mean(
            exact_match_by_condition.get("character_noise", [])
        )
        model["exact_match_inverse"] = mean(
            exact_match_by_condition.get("inverse_relation", [])
        )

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


def answer_entropy(answers):
    """Shannon entropy of the answer distribution, normalized to [0, 1].

    Rosenfeld et al. 2025, "Questioning the Stability of VQA":
    H = -sum_a p(a) log p(a), where p(a) is the fraction of perturbed
    versions yielding answer a. Normalized by log(K) so that H=0 means
    all K versions agree and H=1 means all K answers are distinct.
    Missing / unusable answers are passed as None and are ignored;
    if fewer than 2 usable answers remain, returns None.
    """
    usable = [a for a in answers if a is not None]
    if len(usable) < 2:
        return None
    counts = Counter(usable)
    n = len(usable)
    h = -sum((c / n) * log(c / n) for c in counts.values())
    max_h = log(n)
    return h / max_h if max_h > 0 else 0.0


def comprehensive(original_correct, variant_corrects):
    """CARETS comprehensive accuracy for one question-condition cell.

    True iff the original answer is correct AND every variant answer is
    correct. Variants with no usable answer count as incorrect.
    """
    return bool(original_correct and all(variant_corrects))
