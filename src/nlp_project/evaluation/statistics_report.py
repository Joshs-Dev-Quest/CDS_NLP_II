"""Apply saved statistics settings and present results for the evaluation workflow."""

from dataclasses import replace
from html import escape
import json

from nlp_project.evaluation.statistics import VERSION, evaluate_hypotheses
from nlp_project.workflow_config import statistics_config

# Fixed keys also clear stale MLflow values when a later evaluation is disabled
# or not applicable. None is serialized as null locally and NaN by the publisher.
METRICS = {
    "invariance_difference": "difference",
    "ci95_lower": "ci95_lower",
    "ci95_upper": "ci95_upper",
    "p_value": "p_value",
    "p_value_bonferroni": "p_value_bonferroni",
    "significant": "significant",
    "question_count": "question_count",
    "paired_question_count": "paired_question_count",
    "unpaired_question_count": "unpaired_question_count",
    "incomplete_question_count": "incomplete_question_count",
    "map_count": "map_count",
}


def settings_for_run(directory, enabled, seed):
    configuration = json.loads((directory / "configuration.json").read_text())
    saved = (
        configuration.get("experiment", {}).get("evaluation", {}).get("statistics", {})
    )
    settings = statistics_config(saved)
    overrides = {}
    if enabled is not None:
        overrides["enabled"] = enabled
    if seed is not None:
        overrides["seed"] = seed
    return replace(settings, **overrides)


def calculate_statistics(settings, groups, questions, metadata, comparison):
    models = [model["model_id"] for model in metadata["models"]]
    mode = metadata["execution_mode"]
    if settings.enabled and mode in {"smoke", "pilot", "main"}:
        report = evaluate_hypotheses(
            groups=groups,
            question_maps={q.question_id: q.map_id for q in questions},
            model_ids=models,
            execution_mode=mode,
            comparison_version=comparison,
            seed=settings.seed,
        )
        status = (
            "complete"
            if all(model["status"] == "complete" for model in report["models"])
            else "not_applicable"
        )
        return {**report, "enabled": True, "status": status}
    status = "not_applicable" if settings.enabled else "disabled"
    return {
        "schema_version": 1,
        "method_version": VERSION,
        "comparison_version": comparison,
        "execution_mode": mode,
        "analysis_role": "confirmatory" if mode == "main" else "exploratory",
        "enabled": settings.enabled,
        "status": status,
        "bootstrap_seed": settings.seed,
        "permutation_seed": settings.seed + 1,
        "statistics_sha256": None,
        "models": [
            {
                "model_id": model,
                "status": status,
                "reasons": ["unsupported_execution_mode"] if settings.enabled else [],
            }
            for model in sorted(models)
        ],
    }


def add_statistics_metrics(models, report):
    by_model = {model["model_id"]: model for model in report["models"]}
    for model in models:
        statistics = by_model[model["model_id"]]
        for name, key in METRICS.items():
            value = statistics.get(key)
            model["stats_" + name] = int(value) if type(value) is bool else value


def render_statistics(report):
    """Standalone, escaped HTML; includes unavailable/disabled reasons explicitly."""

    def cell(value):
        return escape("—" if value is None else str(value))

    rows = []
    for model in report["models"]:
        values = (
            model["model_id"],
            model["status"],
            ", ".join(model["reasons"]),
            model.get("question_count"),
            model.get("map_count"),
            model.get("difference"),
            model.get("ci95_lower"),
            model.get("ci95_upper"),
            model.get("p_value"),
            model.get("p_value_bonferroni"),
            model.get("significant"),
        )
        rows.append(
            "<tr>" + "".join(f"<td>{cell(value)}</td>" for value in values) + "</tr>"
        )
    method = {
        key: value for key, value in report.items() if key not in {"models", "pairs"}
    }
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        "<title>Paired invariance hypothesis tests</title>"
        "<style>body{font-family:system-ui;margin:2rem}table{border-collapse:collapse}"
        "th,td{border:1px solid #bbb;padding:.5rem;text-align:left}pre{white-space:pre-wrap}</style>"
        "<h1>Paired invariance hypothesis tests</h1>"
        "<p>Contrast: paraphrase minus character noise. H₀: difference = 0; "
        "H₁: difference ≠ 0. Resampling unit: entire maps; questions remain paired.</p>"
        "<p>95% percentile cluster bootstrap interval; two-sided map permutation test. "
        "Bonferroni: raw p &lt; 0.025 for a two-model family. The interval is unadjusted. "
        "Pilot analyses are exploratory. Few maps can yield coarse p-values and "
        "degenerate intervals; an interval alone is not a significance decision.</p>"
        "<table><thead><tr>"
        + "".join(
            f"<th>{label}</th>"
            for label in (
                "Model",
                "Status",
                "Reasons",
                "Questions",
                "Maps",
                "Difference",
                "CI lower",
                "CI upper",
                "p",
                "Bonferroni p",
                "Significant",
            )
        )
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        + "<h2>Method and provenance</h2><pre>"
        + escape(json.dumps(method, indent=2, ensure_ascii=False))
        + "</pre></html>\n"
    )
