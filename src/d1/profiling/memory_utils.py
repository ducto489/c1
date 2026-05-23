from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Mapping


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def append_csv_rows(
    output_path: Path,
    rows: Iterable[Mapping[str, object]],
    *,
    fieldnames: list[str],
) -> None:
    ensure_parent_dir(output_path)
    file_exists = output_path.exists()
    with output_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_csv_rows(
    output_path: Path,
    rows: Iterable[Mapping[str, object]],
    *,
    fieldnames: list[str],
) -> None:
    ensure_parent_dir(output_path)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
