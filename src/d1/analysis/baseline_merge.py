from __future__ import annotations

import csv
from pathlib import Path

from d1.profiling.memory_utils import write_csv_rows


def merge_baseline_csvs(*, input_paths: list[Path], output_path: Path) -> None:
    if not input_paths:
        raise ValueError("must provide at least one input baseline csv")

    merged_rows: list[dict[str, str]] = []
    expected_fieldnames: list[str] | None = None
    for path in input_paths:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames
            if fieldnames is None:
                raise ValueError(f"baseline csv has no header: {path}")
            if expected_fieldnames is None:
                expected_fieldnames = fieldnames
            elif fieldnames != expected_fieldnames:
                raise ValueError(f"baseline csv fieldnames do not match: {path}")
            merged_rows.extend(reader)

    assert expected_fieldnames is not None
    write_csv_rows(output_path, merged_rows, fieldnames=expected_fieldnames)
