from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch

from d1.benchmark import BaselineMetrics, benchmark_single_device
from d1.model.transformer import TransformerConfig
from d1.profiling.memory_utils import append_csv_rows


SweepName = Literal["seq", "layers", "hidden"]

POLICIES = [
    "save_all",
    "full_layer_recompute",
    "attention_recompute",
    "ffn_recompute",
    "attention_ffn_recompute",
    "uniform_offload",
    "uniform_offload_hooks",
    "uniform_offload_streams",
    "planned_selective_recompute",
]

DEFAULT_POLICIES = [
    "save_all",
    "full_layer_recompute",
    "attention_recompute",
    "ffn_recompute",
    "attention_ffn_recompute",
    "uniform_offload",
]


@dataclass(frozen=True, slots=True)
class SweepConfig:
    sweep_name: str
    sweep_value: int
    num_layers: int
    hidden_size: int
    num_heads: int
    ffn_hidden_size: int
    seq_len: int
    batch_size: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", choices=["seq", "layers", "hidden"], required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--policy-plan-json", type=Path)
    parser.add_argument("--policy-plan-dir", type=Path)
    parser.add_argument(
        "--policies",
        default=",".join(DEFAULT_POLICIES),
        help="Comma-separated policy names to run. Use planned_selective_recompute with --policy-plan-dir for full sweeps.",
    )
    parser.add_argument("--sweep-values", help="Comma-separated sweep values to run from the selected sweep.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip completed (sweep_value, repeat, policy) rows already in output.")
    parser.add_argument("--run-one", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--policy-name", choices=POLICIES, help=argparse.SUPPRESS)
    parser.add_argument("--repeat-index", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--num-layers", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--hidden-size", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--num-heads", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--ffn-hidden-size", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--seq-len", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--sweep-value", type=int, help=argparse.SUPPRESS)
    return parser.parse_args()


def sweep_configs(sweep: SweepName) -> list[SweepConfig]:
    if sweep == "seq":
        return [
            SweepConfig(
                sweep_name="seq",
                sweep_value=seq_len,
                num_layers=8,
                hidden_size=1024,
                num_heads=8,
                ffn_hidden_size=4096,
                seq_len=seq_len,
                batch_size=4,
            )
            for seq_len in [256, 512, 1024, 2048, 4096]
        ]
    if sweep == "layers":
        return [
            SweepConfig(
                sweep_name="layers",
                sweep_value=num_layers,
                num_layers=num_layers,
                hidden_size=1024,
                num_heads=8,
                ffn_hidden_size=4096,
                seq_len=1024,
                batch_size=4,
            )
            for num_layers in [4, 8, 16, 24, 32]
        ]
    return [
        SweepConfig(
            sweep_name="hidden",
            sweep_value=hidden_size,
            num_layers=8,
            hidden_size=hidden_size,
            num_heads=8,
            ffn_hidden_size=hidden_size * 4,
            seq_len=1024,
            batch_size=4,
        )
        for hidden_size in [256, 512, 1024, 2048]
    ]


def output_path_for(sweep: str, output: Path | None) -> Path:
    if output is not None:
        return output
    return Path(f"results/scaling_sweep_{sweep}.csv")


def fieldnames() -> list[str]:
    return [
        "sweep_name",
        "sweep_value",
        "repeat_index",
        "seed",
        "oom_flag",
        "error_message",
        *BaselineMetrics.__dataclass_fields__.keys(),
    ]


def main() -> None:
    args = parse_args()
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    if args.run_one:
        print(json.dumps(run_one(args)), flush=True)
        return

    policies = selected_policies(args.policies)
    configs = filter_sweep_configs(sweep_configs(args.sweep), args.sweep_values)
    run_count = len(configs) * len(policies) * args.repeats
    if args.dry_run:
        print(
            f"sweep={args.sweep} configs={len(configs)} policies={len(policies)} "
            f"repeats={args.repeats} runs={run_count}"
        )
        return

    output_path = output_path_for(args.sweep, args.output)
    completed = 0
    skipped = 0
    completed_keys = existing_keys(output_path) if args.resume else set()
    for config in configs:
        for repeat_index in range(args.repeats):
            seed = repeat_index
            for policy_name in policies:
                key = (config.sweep_value, repeat_index, policy_name)
                if key in completed_keys:
                    skipped += 1
                    continue
                completed += 1
                row = run_one_subprocess(
                    config=config,
                    policy_name=policy_name,
                    repeat_index=repeat_index,
                    seed=seed,
                    args=args,
                )
                append_csv_rows(output_path, [row], fieldnames=fieldnames())
                print(
                    f"[{completed + skipped}/{run_count}] wrote {policy_name} {config.sweep_name}={config.sweep_value}",
                    flush=True,
                )


def existing_keys(output_path: Path) -> set[tuple[int, int, str]]:
    if not output_path.exists():
        return set()
    keys: set[tuple[int, int, str]] = set()
    with output_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            keys.add((int(row["sweep_value"]), int(row["repeat_index"]), str(row["policy_name"])))
    return keys


def selected_policies(raw_policies: str) -> list[str]:
    policies = [policy.strip() for policy in raw_policies.split(",") if policy.strip()]
    if not policies:
        raise ValueError("--policies must name at least one policy")
    unknown = sorted(set(policies) - set(POLICIES))
    if unknown:
        raise ValueError(f"unknown policy names: {unknown}")
    return policies


def filter_sweep_configs(configs: list[SweepConfig], raw_sweep_values: str | None) -> list[SweepConfig]:
    if raw_sweep_values is None:
        return configs
    selected_values = {int(value.strip()) for value in raw_sweep_values.split(",") if value.strip()}
    if not selected_values:
        raise ValueError("--sweep-values must contain at least one integer when provided")
    filtered = [config for config in configs if config.sweep_value in selected_values]
    missing = sorted(selected_values - {config.sweep_value for config in filtered})
    if missing:
        raise ValueError(f"unknown sweep values for selected sweep: {missing}")
    return filtered


def run_one_subprocess(
    *,
    config: SweepConfig,
    policy_name: str,
    repeat_index: int,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, object]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--run-one",
        "--sweep",
        config.sweep_name,
        "--sweep-value",
        str(config.sweep_value),
        "--policy-name",
        policy_name,
        "--repeat-index",
        str(repeat_index),
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--warmup-steps",
        str(args.warmup_steps),
        "--steps",
        str(args.steps),
        "--num-layers",
        str(config.num_layers),
        "--hidden-size",
        str(config.hidden_size),
        "--num-heads",
        str(config.num_heads),
        "--ffn-hidden-size",
        str(config.ffn_hidden_size),
        "--seq-len",
        str(config.seq_len),
        "--batch-size",
        str(config.batch_size),
    ]
    plan_path = plan_path_for_policy(config=config, policy_name=policy_name, args=args)
    if plan_path is not None:
        command.extend(["--policy-plan-json", str(plan_path)])
    result = subprocess.run(
        command,
        check=False,
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        return error_row(
            config=config,
            policy_name=policy_name,
            repeat_index=repeat_index,
            seed=seed,
            error_message=result.stderr.strip() or result.stdout.strip() or f"subprocess exited {result.returncode}",
        )
    return json.loads(result.stdout)


def run_one(args: argparse.Namespace) -> dict[str, object]:
    config = SweepConfig(
        sweep_name=args.sweep,
        sweep_value=int(args.sweep_value),
        num_layers=int(args.num_layers),
        hidden_size=int(args.hidden_size),
        num_heads=int(args.num_heads),
        ffn_hidden_size=int(args.ffn_hidden_size),
        seq_len=int(args.seq_len),
        batch_size=int(args.batch_size),
    )
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    transformer_config = TransformerConfig(
        num_layers=config.num_layers,
        hidden_size=config.hidden_size,
        num_heads=config.num_heads,
        ffn_hidden_size=config.ffn_hidden_size,
        max_seq_len=config.seq_len,
    )
    try:
        metrics = benchmark_single_device(
            transformer_config,
            batch_size=config.batch_size,
            seq_len=config.seq_len,
            policy_name=args.policy_name,
            policy_plan_path=args.policy_plan_json,
            warmup_steps=args.warmup_steps,
            measure_steps=args.steps,
            device=torch.device(args.device),
        )
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return error_row(
            config=config,
            policy_name=str(args.policy_name),
            repeat_index=args.repeat_index,
            seed=args.seed,
            error_message=str(exc),
            oom_flag=True,
        )

    row = {
        "sweep_name": config.sweep_name,
        "sweep_value": config.sweep_value,
        "repeat_index": args.repeat_index,
        "seed": args.seed,
        "oom_flag": False,
        "error_message": "",
    }
    row.update(asdict(metrics))
    return row


def plan_path_for_policy(*, config: SweepConfig, policy_name: str, args: argparse.Namespace) -> Path | None:
    if policy_name != "planned_selective_recompute":
        return None
    if args.policy_plan_json is not None:
        return args.policy_plan_json
    if args.policy_plan_dir is not None:
        config_id = f"layers{config.num_layers}_hidden{config.hidden_size}_seq{config.seq_len}"
        return args.policy_plan_dir / f"{config_id}.json"
    raise ValueError("--policy-plan-json or --policy-plan-dir is required for planned_selective_recompute")


def error_row(
    *,
    config: SweepConfig,
    policy_name: str,
    repeat_index: int,
    seed: int,
    error_message: str,
    oom_flag: bool = False,
) -> dict[str, object]:
    return {
        "sweep_name": config.sweep_name,
        "sweep_value": config.sweep_value,
        "repeat_index": repeat_index,
        "seed": seed,
        "oom_flag": oom_flag,
        "error_message": error_message,
        "config_id": f"layers{config.num_layers}_hidden{config.hidden_size}_seq{config.seq_len}",
        "model_name": "d1_transformer",
        "num_layers": config.num_layers,
        "hidden_size": config.hidden_size,
        "seq_len": config.seq_len,
        "batch_size": config.batch_size,
        "microbatch_count": 1,
        "pipeline_degree": 1,
        "policy_name": policy_name,
        "peak_memory_gpu0_mb": "",
        "peak_memory_gpu1_mb": "",
        "step_time_ms": "",
        "tokens_per_sec": "",
        "notes": "run failed",
    }


if __name__ == "__main__":
    main()
