"""Read, convert and group Map VQA records and resolve local image paths."""

import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from stat import S_ISREG

from nlp_project.data.schema import (
    AnswerType,
    InverseRelation,
    MapType,
    NoiseOperation,
    OriginalQuestion,
    PerturbationType,
    QuestionVariant,
    ReasoningClass,
)
from nlp_project.data.validation import validate_unique_ids


@dataclass
class LoadedDataset:
    """Prepared questions, their variants and checked absolute image paths."""

    questions: list[OriginalQuestion]
    variants_by_question: dict[str, list[QuestionVariant]]
    image_paths: dict[str, Path]


def _csv_value(record: dict[str, str], field: str, *, required: bool = True) -> str:
    value = record.get(field, "")
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a CSV string")
    if required and not value.strip():
        raise ValueError(f"{field} is required and must not be blank")
    return value


def parse_original_question(record: dict[str, str]) -> OriginalQuestion:
    """Convert a prepared CSV record using schema field names.

    Reasoning labels are separated by semicolons. Legend annotations must be
    true or false (case-insensitive). Text and IDs are preserved unchanged.
    Raw MapVerse records need preparation before they can be converted.
    """
    legend = _csv_value(record, "requires_legend").strip().lower()
    if legend not in ("true", "false"):
        raise ValueError("requires_legend must be 'true' or 'false'")
    labels = _csv_value(record, "reasoning_classes").split(";")

    return OriginalQuestion(
        question_id=_csv_value(record, "question_id"),
        map_id=_csv_value(record, "map_id"),
        image_path=Path(_csv_value(record, "image_path")),
        map_type=MapType(_csv_value(record, "map_type").strip()),
        question=_csv_value(record, "question"),
        reference_answer=_csv_value(record, "reference_answer"),
        answer_type=AnswerType(_csv_value(record, "answer_type").strip()),
        reasoning_classes=frozenset(ReasoningClass(label.strip()) for label in labels),
        requires_legend=legend == "true",
    )


def parse_question_variant(record: dict[str, str]) -> QuestionVariant:
    """Convert a prepared variant; absent or blank optional fields become None.

    The schema checks required metadata for each perturbation type. Original
    question references are preserved here, not looked up or validated.
    """
    noise = _csv_value(record, "noise_operation", required=False).strip()
    relation = _csv_value(record, "inverse_relation", required=False).strip()

    return QuestionVariant(
        variant_id=_csv_value(record, "variant_id"),
        original_question_id=_csv_value(record, "original_question_id"),
        question=_csv_value(record, "question"),
        reference_answer=_csv_value(record, "reference_answer"),
        perturbation_type=PerturbationType(
            _csv_value(record, "perturbation_type").strip()
        ),
        noise_operation=NoiseOperation(noise) if noise else None,
        inverse_relation=InverseRelation(relation) if relation else None,
    )


def group_variants_by_question(
    questions: list[OriginalQuestion], variants: list[QuestionVariant]
) -> dict[str, list[QuestionVariant]]:
    """Group variants by original ID, rejecting duplicates and missing references.

    Include questions without variants as empty lists. Preserve question order
    and variant order within each group, without modifying the input records.
    """
    validate_unique_ids(questions, variants)
    groups = {question.question_id: [] for question in questions}
    for variant in variants:
        if variant.original_question_id not in groups:
            raise ValueError(
                f"Variant {variant.variant_id!r} references unknown "
                f"original_question_id: {variant.original_question_id!r}"
            )
        groups[variant.original_question_id].append(variant)
    return groups


def load_csv_records(
    path: str | Path, *, content: bytes | None = None
) -> list[dict[str, str]]:
    """Read UTF-8 CSV records as strings, preserving values and record order.

    Accept a BOM and skip blank lines. Raise ValueError for invalid CSV, missing
    or ambiguous headers, and mismatched row widths. File and encoding errors
    propagate normally. No schema conversion or field validation is performed.
    """
    source = Path(path)
    stream = (
        source.open(encoding="utf-8-sig", newline="")
        if content is None
        else StringIO(content.decode("utf-8-sig"), newline="")
    )
    with stream:
        reader = csv.DictReader(stream, strict=True)
        try:
            columns = reader.fieldnames
            if not columns or any(not column.strip() for column in columns):
                raise ValueError(f"{source}: CSV header must contain column names")
            if len(columns) != len(set(columns)):
                raise ValueError(f"{source}: CSV header contains duplicate columns")

            records = []
            for row in reader:
                # DictReader uses a None key for extra cells and None values
                # for missing cells. Empty CSV cells remain empty strings.
                if None in row or None in row.values():
                    raise ValueError(
                        f"{source}: line {reader.line_num}: "
                        "row width does not match the CSV header"
                    )
                records.append(row)
        except csv.Error as exc:
            raise ValueError(
                f"{source}: line {reader.line_num}: invalid CSV: {exc}"
            ) from exc

    return records


def resolve_image_path(image_path: str | Path, image_dir: str | Path) -> Path:
    """Resolve an image path relative to an existing image directory.

    Return an absolute, symlink-resolved path to a regular file. Reject empty
    strings, absolute image paths and paths outside the resolved image directory
    with ValueError, including escapes through symlinks. Directories and other
    non-regular image targets also raise ValueError. Missing paths raise
    FileNotFoundError; an image_dir that is a file raises NotADirectoryError.
    Other filesystem errors propagate. Image contents are not decoded.
    """
    if isinstance(image_path, str) and not image_path.strip():
        raise ValueError("image_path must not be empty or whitespace-only")
    relative = Path(image_path)
    if relative.is_absolute():
        raise ValueError(f"image_path must be relative to image_dir: {relative}")

    root = Path(image_dir).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"image_dir must be a directory: {root}")

    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"image_path is outside image_dir {root}: {relative}")
    if not S_ISREG(resolved.stat().st_mode):
        raise ValueError(f"image_path must point to a regular file: {resolved}")
    return resolved


def load_dataset(
    questions_csv: str | Path,
    variants_csv: str | Path,
    image_dir: str | Path,
    csv_contents: tuple[bytes, bytes] | None = None,
) -> LoadedDataset:
    """Load prepared CSV files, validate records and links, and check image files.

    Conversion errors name the file and one-based record number (not physical
    CSV line). CSV and filesystem errors propagate from the existing helpers.
    No files or stored relative paths are modified. Header-only CSV files are
    allowed, but the image directory must exist even for an empty dataset.
    """
    questions = []
    contents = csv_contents if csv_contents is not None else (None, None)
    for number, record in enumerate(
        load_csv_records(questions_csv, content=contents[0]), start=1
    ):
        try:
            question = parse_original_question(record)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{questions_csv}: record {number}: {error}") from error
        questions.append(question)

    variants = []
    for number, record in enumerate(
        load_csv_records(variants_csv, content=contents[1]), start=1
    ):
        try:
            variant = parse_question_variant(record)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{variants_csv}: record {number}: {error}") from error
        variants.append(variant)

    groups = group_variants_by_question(questions, variants)

    root = Path(image_dir).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"image_dir must be a directory: {root}")

    image_paths = {}
    for question in questions:
        image_paths[question.question_id] = resolve_image_path(
            question.image_path, root
        )

    return LoadedDataset(
        questions=questions,
        variants_by_question=groups,
        image_paths=image_paths,
    )
