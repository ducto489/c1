from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_merge_baselines_script_combines_rows(tmp_path: Path) -> None:
    baseline_1gpu = tmp_path / "baseline_1gpu.csv"
    baseline_pp2 = tmp_path / "baseline_pp2.csv"
    output = tmp_path / "baseline_gpu.csv"
    fieldnames = [
        "config_id",
        "model_name",
        "num_layers",
        "hidden_size",
        "seq_len",
        "batch_size",
        "microbatch_count",
        "pipeline_degree",
        "policy_name",
        "peak_memory_gpu0_mb",
        "peak_memory_gpu1_mb",
        "step_time_ms",
        "tokens_per_sec",
        "notes",
    ]
    _write_csv(
        baseline_1gpu,
        fieldnames,
        [
            {
                "config_id": "cfg",
                "model_name": "d1_transformer",
                "num_layers": 4,
                "hidden_size": 256,
                "seq_len": 128,
                "batch_size": 2,
                "microbatch_count": 1,
                "pipeline_degree": 1,
                "policy_name": "save_all",
                "peak_memory_gpu0_mb": 100.0,
                "peak_memory_gpu1_mb": 0.0,
                "step_time_ms": 20.0,
                "tokens_per_sec": 12800.0,
                "notes": "",
            }
        ],
    )
    _write_csv(
        baseline_pp2,
        fieldnames,
        [
            {
                "config_id": "cfg_pp2",
                "model_name": "d1_transformer_pipeline",
                "num_layers": 8,
                "hidden_size": 512,
                "seq_len": 512,
                "batch_size": 4,
                "microbatch_count": 2,
                "pipeline_degree": 2,
                "policy_name": "save_all",
                "peak_memory_gpu0_mb": 900.0,
                "peak_memory_gpu1_mb": 1500.0,
                "step_time_ms": 930.0,
                "tokens_per_sec": 2200.0,
                "notes": "",
            }
        ],
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run(
        [
            sys.executable,
            "scripts/merge_baselines.py",
            "--input",
            str(baseline_1gpu),
            "--input",
            str(baseline_pp2),
            "--output",
            str(output),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )

    with output.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert [row["config_id"] for row in rows] == ["cfg", "cfg_pp2"]
