"""Read CSV records and resolve local image files without changing source values."""

import csv
from pathlib import Path
from stat import S_ISREG


def load_csv_records(path: str | Path) -> list[dict[str, str]]:
    """Read UTF-8 CSV records as strings, preserving values and record order.

    Accept a BOM and skip blank lines. Raise ValueError for invalid CSV, missing
    or ambiguous headers, and mismatched row widths. File and encoding errors
    propagate normally. No schema conversion or field validation is performed.
    """
    source = Path(path)
    with source.open(encoding="utf-8-sig", newline="") as stream:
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
