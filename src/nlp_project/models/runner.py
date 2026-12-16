"""Run both configured adapters and persist traceable per-input JSONL rows."""

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import hashlib
import json
import logging
from pathlib import Path
import os
import subprocess
import signal
import threading
from contextlib import contextmanager
from time import perf_counter

from nlp_project.models.config import GenerationConfig, RuntimeConfig
from nlp_project.models.contracts import InferenceInput, ModelAdapter
from nlp_project.models.prompts import PROMPT_INSTRUCTION, PROMPT_VERSION, build_prompt
from nlp_project.run_inputs import CapturedInputs
from nlp_project.workflow_state import initialize_workflow, load_workflow, save_workflow
from nlp_project.tracking import (
    TrackingConfig,
    create_tracking_client,
    ExperimentTracker,
)


@dataclass(frozen=True, kw_only=True)
class RunSummary:
    """Paths and counts for a completed inference run."""

    output_dir: Path
    metadata_path: Path
    results_path: Path
    status: str
    result_count: int
    error_count: int
    workflow_status: str | None = None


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


def _git_provenance() -> dict:
    result = {"git_revision": None, "git_dirty": None}
    try:
        result["git_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        result["git_dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
        )
    except (OSError, subprocess.SubprocessError):
        pass
    return result


@contextmanager
def _handle_termination():
    """Translate Slurm's SIGTERM into an interruption with normal cleanup."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        raise KeyboardInterrupt("received SIGTERM")

    signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _execute_model(adapter, model_meta, inputs, results, metadata, save):
    model_meta["status"] = "running"
    started = perf_counter()
    try:
        save()
        load_started = perf_counter()
        load_error = None
        try:
            adapter.load()
        except Exception as error:
            load_error = error
        finally:
            model_meta["load_seconds"] = perf_counter() - load_started

        for item in inputs:
            row_started = perf_counter()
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
                        status="missing"
                        if not output.raw_answer.strip()
                        else "success",
                    )
                except Exception as generation_error:
                    error = generation_error
            row["duration_seconds"] = perf_counter() - row_started
            if error is not None:
                row["error_type"] = type(error).__name__
                row["error_message"] = str(error)
            results.write(_json_line(row) + "\n")
            results.flush()
            for record in (metadata, model_meta):
                record["result_count"] += 1
                record["error_count"] += int(row["status"] == "error")
                record["missing_count"] += int(row["status"] == "missing")
                record["token_limit_hits"] += int(row["hit_token_limit"] is True)
                record["token_limit_observations"] += int(
                    row["hit_token_limit"] is not None
                )
            save()
        model_meta["status"] = (
            "complete_with_errors"
            if model_meta["error_count"] or model_meta["missing_count"]
            else "complete"
        )
    except BaseException as error:
        model_meta["status"] = (
            "interrupted"
            if isinstance(error, (KeyboardInterrupt, SystemExit))
            else "failed"
        )
        raise
    finally:
        try:
            adapter.close()
        except Exception as error:
            model_meta["close_error"] = {
                "type": type(error).__name__,
                "message": str(error),
            }
            model_meta["close_error_count"] = 1
            if model_meta["status"] == "complete":
                model_meta["status"] = "complete_with_errors"
        model_meta["runtime_seconds"] = perf_counter() - started
        save()


def run_inference(
    *,
    inputs: tuple[InferenceInput, ...],
    adapters: tuple[ModelAdapter, ...],
    output_dir: str | Path,
    generation: GenerationConfig,
    runtime: RuntimeConfig,
    execution_mode: str = "unspecified",
    tracking: TrackingConfig | None = None,
    captured_inputs: CapturedInputs | None = None,
    experiment_settings: dict | None = None,
    defer_tracking_finish: bool = False,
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

    tracking = tracking if tracking is not None else TrackingConfig()
    client_error = None
    try:
        client = create_tracking_client(tracking)
    except (ImportError, ValueError):
        raise  # invalid setup/missing dependency is a preflight error
    except Exception as error:
        client = None
        client_error = {
            "operation": "create_client",
            "type": type(error).__name__,
            "message": str(error),
        }
        logging.getLogger(__name__).warning(
            "MLflow client initialization failed: %s", error
        )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    metadata_path = destination / "metadata.json"
    results_path = destination / "results.jsonl"
    serialized_inputs = [_input_record(item) for item in inputs]
    fingerprint = hashlib.sha256(
        _json_line(serialized_inputs).encode("utf-8")
    ).hexdigest()
    metadata = {
        "schema_version": 2,
        "execution_mode": execution_mode,
        "run_id": destination.name,
        "status": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "finished_at": None,
        "input_count": len(inputs),
        "result_count": 0,
        "error_count": 0,
        "missing_count": 0,
        "token_limit_hits": 0,
        "token_limit_observations": 0,
        "runtime_seconds": None,
        "close_error_count": 0,
        **_git_provenance(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "input_sha256": fingerprint,
        "prompt_version": PROMPT_VERSION,
        "prompt_instruction": PROMPT_INSTRUCTION,
        "prompt_sha256": hashlib.sha256(PROMPT_INSTRUCTION.encode("utf-8")).hexdigest(),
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
                "result_count": 0,
                "missing_count": 0,
                "token_limit_hits": 0,
                "token_limit_observations": 0,
                "runtime_seconds": None,
                "close_error_count": 0,
                "close_error": None,
            }
            for adapter in adapters
        ],
        "tracking": {
            **asdict(tracking),
            "status": "error"
            if client_error
            else "running"
            if tracking.enabled
            else "disabled",
            "experiment_id": None,
            "parent_run_id": None,
            "child_run_ids": {},
            "errors": [client_error] if client_error else [],
        },
    }

    def save():
        _write_metadata(metadata_path, metadata)

    save()
    configuration = {
        "schema_version": 1,
        "generation": metadata["generation"],
        "runtime": metadata["runtime"],
        "models": [
            {
                key: model[key]
                for key in (
                    "model_id",
                    "revision",
                    "trust_remote_code",
                    "preprocessing",
                )
            }
            for model in metadata["models"]
        ],
        "execution_mode": execution_mode,
        "prompt_version": PROMPT_VERSION,
        "prompt_instruction": PROMPT_INSTRUCTION,
        "tracking": asdict(tracking),
    }
    if experiment_settings is not None:
        configuration["experiment"] = experiment_settings
    _write_metadata(destination / "configuration.json", configuration)
    if captured_inputs is not None:
        metadata["evaluation_inputs"] = captured_inputs.save(destination)
        save()
    if defer_tracking_finish:
        initialize_workflow(
            destination,
            evaluation_enabled=(experiment_settings or {})
            .get("evaluation", {})
            .get("enabled", True),
            upload_enabled=tracking.enabled,
        )
    tracker = ExperimentTracker(client, metadata, save) if client is not None else None
    started = perf_counter()
    try:
        with _handle_termination(), results_path.open("x", encoding="utf-8") as results:
            if tracker is not None:
                tracker.start()
            for adapter, model_meta in zip(adapters, metadata["models"], strict=True):
                _execute_model(adapter, model_meta, inputs, results, metadata, save)
        metadata["status"] = (
            "complete_with_errors"
            if any(model["status"] != "complete" for model in metadata["models"])
            else "complete"
        )
    except BaseException as error:
        metadata["status"] = (
            "interrupted"
            if isinstance(error, (KeyboardInterrupt, SystemExit))
            else "failed"
        )
        metadata["execution_error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        raise
    finally:
        metadata["close_error_count"] = sum(
            model["close_error_count"] for model in metadata["models"]
        )
        metadata["runtime_seconds"] = perf_counter() - started
        metadata["finished_at"] = datetime.now(UTC).isoformat()
        save()
        if defer_tracking_finish:
            state = load_workflow(destination)
            state["inference"] = {"status": metadata["status"]}
            if metadata["status"] in {"failed", "interrupted"}:
                state["status"] = metadata["status"]
            save_workflow(destination, state)
        elif tracker is not None:
            tracker.finish(destination)
    return RunSummary(
        output_dir=destination,
        metadata_path=metadata_path,
        results_path=results_path,
        status=metadata["status"],
        result_count=metadata["result_count"],
        error_count=metadata["error_count"] + metadata["close_error_count"],
    )
