"""Local workflow status, independent of inference metadata and upload receipts."""

import json
import os
from pathlib import Path


def save_workflow(directory, state):
    path = Path(directory) / "workflow.json"
    temporary = path.with_name(".workflow.json.tmp")
    temporary.write_text(
        json.dumps(state, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def initialize_workflow(directory, *, evaluation_enabled, upload_enabled):
    state = {
        "schema_version": 1,
        "status": "running",
        "inference": {"status": "running"},
        "evaluation": {
            "enabled": evaluation_enabled,
            "status": "pending" if evaluation_enabled else "disabled",
        },
        "upload": {
            "enabled": upload_enabled,
            "status": "pending" if upload_enabled else "disabled",
        },
    }
    save_workflow(directory, state)
    return state


def load_workflow(directory):
    state = json.loads((Path(directory) / "workflow.json").read_text(encoding="utf-8"))
    if (
        not isinstance(state, dict)
        or type(state.get("schema_version")) is not int
        or state["schema_version"] != 1
    ):
        raise ValueError("Unsupported workflow.json schema version")
    for name in ("inference", "evaluation", "upload"):
        if not isinstance(state.get(name), dict) or not isinstance(
            state[name].get("status"), str
        ):
            raise ValueError(f"Invalid workflow.json stage: {name}")
    for name in ("evaluation", "upload"):
        if type(state[name].get("enabled")) is not bool:
            raise ValueError(f"workflow.json {name}.enabled must be a boolean")
    return state


def overall_status(state):
    if state["inference"]["status"] == "interrupted":
        return "interrupted"
    if state["inference"]["status"] != "complete":
        return "failed"
    if any(
        state[name]["status"] not in {"complete", "disabled"}
        for name in ("evaluation", "upload")
    ):
        return "failed"
    return "complete"
