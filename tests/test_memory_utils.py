from pathlib import Path

from d1.profiling.memory_utils import append_csv_rows, ensure_parent_dir


def test_ensure_parent_dir_creates_missing_parent(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "file.csv"

    ensure_parent_dir(target)

    assert target.parent.exists()


def test_append_csv_rows_writes_header_once(tmp_path: Path) -> None:
    output = tmp_path / "results.csv"

    append_csv_rows(output, [{"a": 1, "b": "x"}], fieldnames=["a", "b"])
    append_csv_rows(output, [{"a": 2, "b": "y"}], fieldnames=["a", "b"])

    assert output.read_text().splitlines() == [
        "a,b",
        "1,x",
        "2,y",
    ]
