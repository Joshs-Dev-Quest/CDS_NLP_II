"""Prepare, explicitly run, or report on a calibration/runtime pilot."""

import argparse
import json
from pathlib import Path

from nlp_project.pilot import prepare_pilot, load_pilot, generate_pilot_report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Select inputs locally without model loading"
    )
    prepare.add_argument("--questions-csv", type=Path, required=True)
    prepare.add_argument("--variants-csv", type=Path, required=True)
    prepare.add_argument("--image-dir", type=Path, required=True)
    prepare.add_argument("--config", type=Path, default=Path("configs/models.toml"))
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--max-originals", type=int, default=18)
    prepare.add_argument("--per-map-type", type=int, default=3)
    prepare.add_argument("--long-question-id", action="append", default=[])
    run = commands.add_parser(
        "run", help="Validate or explicitly execute prepared inputs"
    )
    run.add_argument("--pilot-dir", type=Path, required=True)
    run.add_argument("--output-dir", type=Path)
    run.add_argument(
        "--image-dir", type=Path, help="Override image root after moving to the server"
    )
    run.add_argument(
        "--models",
        nargs="+",
        choices=("qwen", "internvl"),
        default=["qwen", "internvl"],
    )
    run.add_argument("--dry-run", action="store_true")
    run.add_argument(
        "--run-inference",
        action="store_true",
        help="Explicitly allow loading real model weights",
    )
    report = commands.add_parser(
        "report", help="Summarize stored results without inference"
    )
    report.add_argument("--pilot-dir", type=Path, required=True)
    report.add_argument("--run-dir", type=Path, required=True)
    report.add_argument("--output-dir", type=Path, required=True)
    report.add_argument("--review-csv", type=Path)
    report.add_argument("--safety-factor", type=float, default=1.25)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare_pilot(
                questions_csv=args.questions_csv,
                variants_csv=args.variants_csv,
                image_dir=args.image_dir,
                config_path=args.config,
                output_dir=args.output_dir,
                max_originals=args.max_originals,
                per_map_type=args.per_map_type,
                long_question_ids=args.long_question_id,
            )
            print(
                json.dumps(
                    {
                        "pilot_dir": str(args.output_dir),
                        "original_count": len(result["selected_originals"]),
                        "input_count": len(result["inputs"]),
                        "long_question_ids": result["long_question_ids"],
                    },
                    indent=2,
                )
            )
        elif args.command == "run":
            if not args.dry_run and not args.run_inference:
                parser.error(
                    "execution requires --run-inference; use --dry-run for local validation"
                )
            plan = load_pilot(args.pilot_dir)
            from nlp_project.pipeline import run_experiment

            result = run_experiment(
                questions_csv=args.pilot_dir / "questions.csv",
                variants_csv=args.pilot_dir / "variants.csv",
                image_dir=args.image_dir or plan["image_dir"],
                config_path=args.pilot_dir / "models.toml",
                mode="pilot",
                models=tuple(args.models),
                output_dir=args.output_dir,
                dry_run=args.dry_run,
            )
            if args.dry_run:
                print(json.dumps(result, indent=2))
            else:
                print(f"{result.status}: {result.output_dir}")
                return 0 if result.status == "complete" else 1
        else:
            result = generate_pilot_report(
                pilot_dir=args.pilot_dir,
                run_dir=args.run_dir,
                output_dir=args.output_dir,
                review_csv=args.review_csv,
                safety_factor=args.safety_factor,
            )
            print(
                json.dumps(
                    {
                        "report_dir": str(args.output_dir),
                        "ready_for_manual_config_update": result[
                            "ready_for_manual_config_update"
                        ],
                        "sequential_projected_seconds": result[
                            "sequential_projected_seconds"
                        ],
                    },
                    indent=2,
                )
            )
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
