"""Prepared-data loading and validated inference execution."""

from pathlib import Path
from dataclasses import asdict, replace

from nlp_project.data.loader import LoadedDataset, load_dataset
from nlp_project.tracking import TrackingConfig
from nlp_project.run_inputs import CapturedInputs
from nlp_project.workflow_config import WorkflowConfig


def run_pipeline(
    questions_csv: str | Path,
    variants_csv: str | Path,
    image_dir: str | Path,
    csv_contents: tuple[bytes, bytes] | None = None,
) -> LoadedDataset:
    """Load the dataset for subsequent pipeline stages."""
    # Load question text and reference answers; IDs, categories and annotations;
    # variants and their links to original questions; and image paths.
    # Image files are checked for existence, but their contents are not loaded.
    dataset = load_dataset(
        questions_csv=questions_csv,
        variants_csv=variants_csv,
        image_dir=image_dir,
        csv_contents=csv_contents,
    )
    return dataset


def run_experiment(
    *,
    questions_csv: str | Path,
    variants_csv: str | Path,
    image_dir: str | Path,
    config_path: str | Path,
    mode: str,
    models: tuple[str, ...] = ("qwen", "internvl"),
    output_dir: str | Path | None = None,
    dry_run: bool = False,
    tracking: TrackingConfig | None = None,
    workflow_config: WorkflowConfig | None = None,
    postprocess: bool = False,
):
    """Validate and execute smoke, pilot, or main inference.

    Smoke uses the first original only; pilot uses all supplied prepared inputs.
    Dry-run performs the same preflight but never constructs an adapter or writes
    files. Main additionally enforces completeness and calibrated output limits.
    """
    from datetime import UTC, datetime
    from uuid import uuid4

    from nlp_project.data.completeness import validate_main_dataset
    from nlp_project.models.config import load_model_config
    from nlp_project.models.inputs import build_inference_inputs
    from nlp_project.models.runner import run_inference

    tracking = tracking if tracking is not None else TrackingConfig()
    if mode not in ("smoke", "pilot", "main"):
        raise ValueError("mode must be smoke, pilot, or main")
    if (
        not models
        or len(set(models)) != len(models)
        or not set(models) <= {"qwen", "internvl"}
    ):
        raise ValueError("models must be unique selections of qwen and internvl")
    if mode == "main" and set(models) != {"qwen", "internvl"}:
        raise ValueError("main requires both models")
    captured = CapturedInputs.read(questions_csv, variants_csv, config_path)
    config = load_model_config(config_path, content=captured.models)
    dataset = run_pipeline(
        questions_csv, variants_csv, image_dir, (captured.questions, captured.variants)
    )
    inputs = build_inference_inputs(dataset)
    if not inputs:
        raise ValueError("inference requires a non-empty dataset")
    if mode == "main":
        validate_main_dataset(dataset)
        config.require_calibrated_output()
    if mode == "smoke":
        inputs = inputs[:1]
    if output_dir is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output_dir = Path("runs") / f"{mode}-{stamp}-{uuid4().hex[:8]}"
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    # Check the nearest existing ancestor without creating the destination.
    ancestor = output_dir.absolute().parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise NotADirectoryError(ancestor)
    plan = {
        "mode": mode,
        "models": list(models),
        "input_count": len(inputs),
        "expected_results": len(inputs) * len(models),
        "output_dir": str(output_dir),
        "output_limit_provisional": config.generation.output_limit_provisional,
        "tracking": asdict(tracking),
    }
    if postprocess:
        plan["evaluation"] = {
            "enabled": workflow_config.evaluation.enabled if workflow_config else True
        }
    if dry_run:
        return plan
    from nlp_project.models.qwen import QwenAdapter
    from nlp_project.models.internvl import InternVLAdapter

    adapter_classes = {"qwen": QwenAdapter, "internvl": InternVLAdapter}
    adapters = tuple(
        adapter_classes[name](getattr(config, name), config.generation, config.runtime)
        for name in models
    )
    result = run_inference(
        inputs=inputs,
        adapters=adapters,
        output_dir=output_dir,
        generation=config.generation,
        runtime=config.runtime,
        execution_mode=mode,
        tracking=tracking,
        captured_inputs=captured,
        defer_tracking_finish=postprocess,
        experiment_settings={
            "questions_csv": str(Path(questions_csv).resolve()),
            "variants_csv": str(Path(variants_csv).resolve()),
            "models_config": str(Path(config_path).resolve()),
            "image_dir": str(Path(image_dir).resolve()),
            "output_dir": str(output_dir.resolve()),
            "selected_models": list(models),
            "workflow_config": str(workflow_config.source) if workflow_config else None,
            "evaluation": {
                "enabled": workflow_config.evaluation.enabled
                if workflow_config
                else True
            },
            "automatic_workflow": postprocess,
        },
    )
    if postprocess:
        from nlp_project.postprocess import complete_workflow

        completed = complete_workflow(result.output_dir)
        result = replace(result, workflow_status=completed["status"])
    return result
