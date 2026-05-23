from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


def _load_run_scaling_sweep():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_scaling_sweep.py"
    spec = importlib.util.spec_from_file_location("run_scaling_sweep", script_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_scaling_sweep"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_scaling_sweep_accepts_planned_selective_recompute_with_plan_path(tmp_path: Path) -> None:
    run_scaling_sweep = _load_run_scaling_sweep()
    plan_path = tmp_path / "policy_plan.json"
    plan_path.write_text(json.dumps({"config_id": "layers1_hidden16_seq8", "policy": []}), encoding="utf-8")
    args = argparse.Namespace(
        sweep="seq",
        sweep_value=8,
        policy_name="planned_selective_recompute",
        repeat_index=0,
        seed=0,
        device="cpu",
        warmup_steps=0,
        steps=1,
        num_layers=1,
        hidden_size=16,
        num_heads=4,
        ffn_hidden_size=32,
        seq_len=8,
        batch_size=1,
        policy_plan_json=plan_path,
    )

    row = run_scaling_sweep.run_one(args)

    assert row["policy_name"] == "planned_selective_recompute"
    assert "runtime selective checkpoint" in row["notes"]


def test_scaling_sweep_filters_selected_values() -> None:
    run_scaling_sweep = _load_run_scaling_sweep()

    configs = run_scaling_sweep.filter_sweep_configs(run_scaling_sweep.sweep_configs("seq"), "512,2048")

    assert [config.sweep_value for config in configs] == [512, 2048]
