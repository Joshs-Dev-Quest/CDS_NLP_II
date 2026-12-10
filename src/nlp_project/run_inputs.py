"""Versioned, checksummed source snapshots for reproducible run evaluation."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


MANIFEST = "inputs/manifest.json"
SOURCES = (
    "inputs/original_questions.csv",
    "inputs/variant_questions.csv",
    "inputs/models.toml",
)


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def json_bytes(value) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


@dataclass(frozen=True)
class CapturedInputs:
    questions: bytes
    variants: bytes
    models: bytes

    @classmethod
    def read(cls, questions_csv, variants_csv, models_config):
        return cls(
            *(
                Path(path).read_bytes()
                for path in (questions_csv, variants_csv, models_config)
            )
        )

    def save(self, directory):
        directory = Path(directory)
        (directory / "inputs").mkdir()
        files = {}
        for name, content in zip(
            SOURCES, (self.questions, self.variants, self.models), strict=True
        ):
            (directory / name).write_bytes(content)
            files[name] = {"sha256": sha256(content), "size_bytes": len(content)}
        manifest = {
            "schema_version": 1,
            "files": files,
            "configuration_sha256": sha256(
                (directory / "configuration.json").read_bytes()
            ),
        }
        content = json_bytes(manifest)
        (directory / MANIFEST).write_bytes(content)
        return {"schema_version": 1, "manifest_sha256": sha256(content)}


def validate_snapshot(directory, metadata=None):
    """Return the manifest, or None for a legacy run; never hide damaged inputs."""
    directory = Path(directory)
    if metadata is None:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    reference = metadata.get("evaluation_inputs")
    if "evaluation_inputs" not in metadata:
        if (directory / MANIFEST).exists():
            raise ValueError(
                "Unreferenced input snapshot: metadata.evaluation_inputs is missing"
            )
        return None
    if (
        not isinstance(reference, dict)
        or type(reference.get("schema_version")) is not int
        or reference.get("schema_version") != 1
    ):
        raise ValueError("Unsupported evaluation input snapshot version")
    try:
        content = (directory / MANIFEST).read_bytes()
        if sha256(content) != reference.get("manifest_sha256"):
            raise ValueError(f"Input snapshot checksum mismatch: {MANIFEST}")
        manifest = json.loads(content)
        if (
            not isinstance(manifest, dict)
            or type(manifest.get("schema_version")) is not int
            or manifest.get("schema_version") != 1
        ):
            raise ValueError("Unsupported input manifest version")
        files = manifest.get("files")
        if not isinstance(files, dict) or set(files) != set(SOURCES):
            raise ValueError(
                "Input manifest must describe both CSVs and the model configuration"
            )
        for name in SOURCES:
            record = files[name]
            content = (directory / name).read_bytes()
            if (
                not isinstance(record, dict)
                or record.get("sha256") != sha256(content)
                or record.get("size_bytes") != len(content)
            ):
                raise ValueError(f"Input snapshot checksum mismatch: {name}")
        if manifest.get("configuration_sha256") != sha256(
            (directory / "configuration.json").read_bytes()
        ):
            raise ValueError("Input snapshot checksum mismatch: configuration.json")
    except (OSError, ValueError) as error:
        raise ValueError(f"Invalid input snapshot in {directory}: {error}") from error
    return manifest


def artifact_files(directory, metadata=None):
    manifest = validate_snapshot(directory, metadata)
    return (
        "configuration.json",
        "results.jsonl",
        *((*SOURCES, MANIFEST) if manifest else ()),
        "metadata.json",
    )


def evaluation_paths(
    directory, questions_csv=None, variants_csv=None, *, require_variants=True
):
    """Prefer frozen inputs; legacy runs require explicit, caller-selected CSVs."""
    directory = Path(directory)
    manifest = validate_snapshot(directory)
    supplied = (questions_csv, variants_csv) if require_variants else (questions_csv,)
    names = SOURCES[: len(supplied)]
    if manifest is None:
        flags = (
            "--questions-csv and --variants-csv"
            if require_variants
            else "--questions-csv"
        )
        if any(path is None for path in supplied):
            raise ValueError(
                f"Legacy run has no input snapshot; provide {flags} explicitly using the CSVs originally used for this run"
            )
        return tuple(Path(path).expanduser().resolve() for path in supplied)
    for name, path in zip(names, supplied, strict=True):
        if (
            path is not None
            and sha256(Path(path).expanduser().read_bytes())
            != manifest["files"][name]["sha256"]
        ):
            raise ValueError(
                f"Explicit CSV differs from the frozen run input {name}; omit the CSV override to use the saved snapshot"
            )
    return tuple(directory / name for name in names)
