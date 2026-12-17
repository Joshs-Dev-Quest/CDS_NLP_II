#!/usr/bin/env python3
"""List questions whose variant group is incomplete in a saved run."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument(
    "run_dir", type=Path, help="e.g. tools/mlflow/mlflow-data/runs/pilot-4164"
)
parser.add_argument("--output", type=Path, default=None)
args = parser.parse_args()

metrics_dirs = sorted(
    (args.run_dir / "evaluation" / "metrics").iterdir(),
    key=lambda p: p.stat().st_mtime,
)
if not metrics_dirs:
    raise SystemExit(f"No metrics directories under {args.run_dir}")
metrics_dir = metrics_dirs[-1]
print(f"Using metrics from {metrics_dir.name}")

incomplete = set()
for line in (metrics_dir / "groups.jsonl").read_text().splitlines():
    row = json.loads(line)
    if row.get("condition") in {"paraphrase", "noise"} and not row.get(
        "complete", True
    ):
        incomplete.add(row["original_question_id"])

print(f"{len(incomplete)} incomplete questions:")
for qid in sorted(incomplete):
    print(f"  {qid}")

output = args.output or (args.run_dir.parent / "incomplete_questions.txt")
output.write_text("\n".join(sorted(incomplete)) + "\n")
print(f"Saved to {output}")
