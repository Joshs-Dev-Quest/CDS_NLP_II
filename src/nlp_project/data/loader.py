"""Read CSV records without changing their source values."""

import csv
from pathlib import Path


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
