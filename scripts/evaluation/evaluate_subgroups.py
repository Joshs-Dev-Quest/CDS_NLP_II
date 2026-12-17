"""Subgroup error distribution (MET-05) for invariance and equivariance.

Reads groups.jsonl (from a metrics run) and original_questions.csv,
joins by original_question_id, and aggregates:
  - paraphrase / noise invariance rates
  - inverse equivariance rates per answer_class (direction / entity)
by map_type, reasoning_classes (multi-label), and requires_legend.

Writes subgroups.json next to the input.

Usage:
    python scripts/evaluation/evaluate_subgroups.py \\
        --metrics-dir path/to/evaluation/metrics/<sha> \\
        --questions data/03-prepared/original_questions.csv \\
        --output path/to/subgroups.json
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


def load_question_attributes(path):
    """Return {question_id: {map_type, reasoning_classes, requires_legend}}."""
    attrs = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            qid = row["question_id"]
            raw_classes = row.get("reasoning_classes") or ""
            classes = tuple(
                c.strip()
                for c in re.split(r"[|,;]", raw_classes)
                if c.strip()
            )
            attrs[qid] = {
                "map_type": (row.get("map_type") or "").strip(),
                "reasoning_classes": classes,
                "requires_legend": (row.get("requires_legend") or "").strip().lower()
                in {"true", "1", "yes"},
            }
    return attrs


def load_groups(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _mean(values):
    return sum(values) / len(values) if values else None


def aggregate(question_attrs, groups):
    """Return {model_id: {subgroup_key: {...metrics...}}}."""
    inv = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    equi = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for row in groups:
        model = row["model_id"]
        qid = row["original_question_id"]
        attrs = question_attrs.get(qid)
        if attrs is None:
            continue
        subgroup_keys = (
            [f"map_type:{attrs['map_type']}"]
            + [f"reasoning_class:{c}" for c in attrs["reasoning_classes"]]
            + [f"requires_legend:{attrs['requires_legend']}"]
        )
        condition = row.get("condition")
        if condition in ("paraphrase", "noise"):
            for key in subgroup_keys:
                inv[model][key][condition].append(int(row["stable"]))
        elif condition == "inverse_relation":
            cls = row.get("answer_class", "unsupported")
            for key in subgroup_keys:
                equi[model][key][cls].append(int(row.get("equivariant", False)))

    out = {}
    for model in set(inv) | set(equi):
        out[model] = {}
        for key, conds in inv.get(model, {}).items():
            out[model][key] = {
                "paraphrase_invariance_rate": _mean(conds["paraphrase"]),
                "paraphrase_group_count": len(conds["paraphrase"]),
                "noise_invariance_rate": _mean(conds["noise"]),
                "noise_group_count": len(conds["noise"]),
            }
        for key, classes in equi.get(model, {}).items():
            entry = out[model].setdefault(key, {})
            for cls, values in classes.items():
                entry[f"inverse_equivariance_rate_{cls}"] = _mean(values)
                entry[f"inverse_{cls}_pair_count"] = len(values)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", required=True,
                        help="directory containing groups.jsonl")
    parser.add_argument("--questions", required=True,
                        help="original_questions.csv (with subgroups)")
    parser.add_argument("--output", required=True,
                        help="where to write subgroups.json")
    args = parser.parse_args()

    attrs = load_question_attributes(args.questions)
    groups = list(load_groups(Path(args.metrics_dir) / "groups.jsonl"))
    report = {
        "source_metrics_dir": str(args.metrics_dir),
        "source_questions": str(args.questions),
        "question_count": len(attrs),
        "analysis_role": "exploratory",
        "subgroups": aggregate(attrs, groups),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()