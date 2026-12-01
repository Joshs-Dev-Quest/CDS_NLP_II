"""Explicit GPU smoke check, outside pytest and PR CI. May download weights."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from nlp_project.models.config import load_model_config
from nlp_project.models.contracts import InferenceInput
from nlp_project.models.internvl import InternVLAdapter


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-gpu-smoke", action="store_true", help="Explicitly enable model loading"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/models.toml"))
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--question", required=True)
    args = parser.parse_args(argv)
    if not args.run_gpu_smoke:
        parser.error("model loading requires --run-gpu-smoke")
    config = load_model_config(args.config)
    if not config.runtime.device.startswith("cuda"):
        parser.error("GPU smoke check requires a CUDA configuration")
    image_path = args.image.resolve(strict=True)
    if not image_path.is_file():
        parser.error("--image must be a local image file")
    request = InferenceInput(
        original_question_id="smoke",
        map_id="smoke",
        question=args.question,
        image_path=image_path,
    )
    adapter = InternVLAdapter(config.internvl, config.generation, config.runtime)
    try:
        adapter.load()
        output = adapter.generate(request)
        if not output.raw_answer.strip():
            raise RuntimeError("InternVL returned an empty answer")
        print(
            json.dumps(
                {
                    "model_id": config.internvl.model_id,
                    "revision": config.internvl.revision,
                    "runtime": asdict(config.runtime),
                    "generation": asdict(config.generation),
                    "output": asdict(output),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
