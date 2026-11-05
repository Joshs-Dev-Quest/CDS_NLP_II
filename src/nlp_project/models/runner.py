"""Run both configured adapters and persist traceable per-input JSONL rows."""

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import os

from nlp_project.models.config import GenerationConfig, RuntimeConfig
from nlp_project.models.contracts import InferenceInput, ModelAdapter
from nlp_project.models.prompts import PROMPT_INSTRUCTION, PROMPT_VERSION, build_prompt


@dataclass(frozen=True, kw_only=True)
class RunSummary:
    """Paths and counts for a completed inference run."""

    output_dir: Path
    metadata_path: Path
    results_path: Path
    status: str
    result_count: int
    error_count: int


def _json_line(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _write_metadata(path: Path, metadata: dict) -> None:
    """Atomically replace metadata so crashes leave a readable run manifest."""
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def _input_record(item: InferenceInput) -> dict:
    return {
        "input_id": item.input_id,
        "original_question_id": item.original_question_id,
        "variant_id": item.variant_id,
        "map_id": item.map_id,
        "question": item.question,
        "image_path": str(item.image_path),
        "perturbation_type": (
            item.perturbation_type.value if item.perturbation_type is not None else None
        ),
    }


def run_inference(
    *,
    inputs: tuple[InferenceInput, ...],
    adapters: tuple[ModelAdapter, ...],
    output_dir: str | Path,
    generation: GenerationConfig,
    runtime: RuntimeConfig,
    execution_mode: str = "unspecified",
) -> RunSummary:
    """Run Qwen and InternVL on the same inputs and create a new run directory.

    Each JSONL row is flushed as it is written. Missing answers and model errors
    remain rows rather than disappearing from the denominator. Loading and
    generation errors do not stop the other inputs or model from running.
    Existing output directories are rejected to prevent accidental overwrite.
    """
    model_ids = [adapter.config.model_id for adapter in adapters]
    required = {"Qwen/Qwen2.5-VL-7B-Instruct", "OpenGVLab/InternVL3-8B"}
    if (
        not model_ids
        or len(set(model_ids)) != len(model_ids)
        or not set(model_ids) <= required
    ):
        raise ValueError("adapters must be unique selections of Qwen and InternVL")
    input_ids = [item.input_id for item in inputs]
    if len(input_ids) != len(set(input_ids)):
        raise ValueError("inference input IDs must be unique")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    metadata_path = destination / "metadata.json"
    results_path = destination / "results.jsonl"
    serialized_inputs = [_input_record(item) for item in inputs]
    fingerprint = hashlib.sha256(
        _json_line(serialized_inputs).encode("utf-8")
    ).hexdigest()
    metadata = {
        "schema_version": 1,
        "execution_mode": execution_mode,
        "run_id": destination.name,
        "status": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "finished_at": None,
        "input_count": len(inputs),
        "result_count": 0,
        "error_count": 0,
        "missing_count": 0,
        "input_sha256": fingerprint,
        "prompt_version": PROMPT_VERSION,
        "prompt_instruction": PROMPT_INSTRUCTION,
        "generation": asdict(generation),
        "runtime": asdict(runtime),
        "models": [
            {
                "model_id": adapter.config.model_id,
                "revision": adapter.config.revision,
                "trust_remote_code": adapter.config.trust_remote_code,
                "preprocessing": asdict(adapter.config.preprocessing),
                "status": "pending",
                "load_seconds": None,
                "error_count": 0,
                "close_error": None,
            }
            for adapter in adapters
        ],
    }
    _write_metadata(metadata_path, metadata)
    result_count = 0
    error_count = 0

    with results_path.open("x", encoding="utf-8") as results:
        for adapter, model_meta in zip(adapters, metadata["models"], strict=True):
            model_meta["status"] = "running"
            _write_metadata(metadata_path, metadata)
            load_started = datetime.now(UTC)
            load_error = None
            try:
                adapter.load()
            except Exception as error:  # preserve one error row for every input
                load_error = error
            model_meta["load_seconds"] = (
                datetime.now(UTC) - load_started
            ).total_seconds()

            for item in inputs:
                started = datetime.now(UTC)
                row = {
                    "model_id": adapter.config.model_id,
                    "model_revision": adapter.config.revision,
                    **_input_record(item),
                    "prompt_version": PROMPT_VERSION,
                    "prompt": build_prompt(item.question),
                    "status": "error",
                    "raw_answer": None,
                    "generated_tokens": None,
                    "hit_token_limit": None,
                }
                error = load_error
                if error is None:
                    try:
                        output = adapter.generate(item)
                        row.update(
                            raw_answer=output.raw_answer,
                            generated_tokens=output.generated_tokens,
                            hit_token_limit=output.hit_token_limit,
                            status=(
                                "missing"
                                if not output.raw_answer.strip()
                                else "success"
                            ),
                        )
                    except Exception as generation_error:
                        error = generation_error
                row["duration_seconds"] = (datetime.now(UTC) - started).total_seconds()
                if error is not None:
                    row["error_type"] = type(error).__name__
                    row["error_message"] = str(error)
                    error_count += 1
                    model_meta["error_count"] += 1
                results.write(_json_line(row) + "\n")
                results.flush()
                if row["status"] == "missing":
                    metadata["missing_count"] += 1
                result_count += 1
                metadata["result_count"] = result_count
                metadata["error_count"] = error_count
                _write_metadata(metadata_path, metadata)

            try:
                adapter.close()
            except Exception as error:
                model_meta["close_error"] = {
                    "type": type(error).__name__,
                    "message": str(error),
                }
            model_meta["status"] = (
                "complete_with_errors" if model_meta["error_count"] else "complete"
            )
            _write_metadata(metadata_path, metadata)

    close_errors = sum(model["close_error"] is not None for model in metadata["models"])
    metadata["status"] = (
        "complete_with_errors"
        if error_count or close_errors or metadata["missing_count"]
        else "complete"
    )
    metadata["finished_at"] = datetime.now(UTC).isoformat()
    _write_metadata(metadata_path, metadata)
    return RunSummary(
        output_dir=destination,
        metadata_path=metadata_path,
        results_path=results_path,
        status=metadata["status"],
        result_count=result_count,
        error_count=error_count + close_errors,
    )
