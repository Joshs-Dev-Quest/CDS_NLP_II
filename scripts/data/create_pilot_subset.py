#!/usr/bin/env python3
"""Build a small stratified pilot from approved data, excluding incomplete questions."""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--source-dir", type=Path, default=Path("data/02-reviewed"))
parser.add_argument(
    "--output-dir", type=Path, required=True, help="e.g. data/03-prepared/pilot"
)
parser.add_argument(
    "--incomplete-file",
    type=Path,
    default=None,
    help="One question ID per line (from find_incomplete.py)",
)
parser.add_argument("--max-originals", type=int, default=18)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

exclude = set()
if args.incomplete_file and args.incomplete_file.exists():
    exclude = {
        line.strip()
        for line in args.incomplete_file.read_text().splitlines()
        if line.strip()
    }
    print(f"Excluding {len(exclude)}: {sorted(exclude)}")

questions = pd.read_csv(args.source_dir / "original_questions.csv", dtype=str)
variants = pd.read_csv(args.source_dir / "variant_questions.csv", dtype=str)
print(f"Source: {len(questions)} questions, {len(variants)} variants")

questions = questions[~questions["question_id"].isin(exclude)]
variants = variants[~variants["original_question_id"].isin(exclude)]
print(f"After exclusion: {len(questions)} questions, {len(variants)} variants")

random.seed(args.seed)
per_type = max(1, args.max_originals // 3)
by_type: dict[str, list[str]] = defaultdict(list)
for _, row in questions.iterrows():
    by_type[row["map_type"]].append(row["question_id"])

sampled: list[str] = []
for map_type, ids in sorted(by_type.items()):
    n = min(per_type, len(ids))
    pick = random.sample(ids, n)
    sampled.extend(pick)
    print(f"  {map_type}: {n} of {len(ids)}")

sampled_questions = questions[questions["question_id"].isin(sampled)]
sampled_variants = variants[variants["original_question_id"].isin(sampled)]

args.output_dir.mkdir(parents=True, exist_ok=True)
sampled_questions.to_csv(args.output_dir / "original_questions.csv", index=False)
sampled_variants.to_csv(args.output_dir / "variant_questions.csv", index=False)

print(f"\nWrote {args.output_dir}/original_questions.csv: {len(sampled_questions)}")
print(f"Wrote {args.output_dir}/variant_questions.csv: {len(sampled_variants)}")
for vtype, count in Counter(sampled_variants["perturbation_type"]).most_common():
    print(f"  {vtype}: {count}")
