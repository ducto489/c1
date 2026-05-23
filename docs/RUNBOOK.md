# D1 Runbook

Run repo commands through the project virtualenv. Prefer the existing wrapper scripts.

Important behavior: the measurement scripts now overwrite their output CSVs on each run. A refresh command rewrites the artifact; it does not append another block of rows.

Sandbox note: on 2026-05-15, `nvidia-smi` and PyTorch CUDA discovery failed inside the sandbox, while outside-sandbox execution saw both RTX A6000 GPUs and ran `cuda:1` benchmarks successfully. If CUDA appears unavailable from the default shell, retry the GPU command outside the sandbox before treating the workstation as down.

## Always Safe

Verify the CPU-safe test suite:

```bash
UV_CACHE_DIR=/tmp/uv-cache PYTHONPATH=src uv run --no-project --python .venv/bin/python pytest -q
```

CPU smoke runs:

```bash
bash scripts/run_baseline_1gpu.sh --device cpu
bash scripts/run_baseline_pp2.sh --device0 cpu --device1 cpu
bash scripts/run_with_uv.sh scripts/profile_activations.py --device cpu
bash scripts/run_with_uv.sh scripts/profile_pipeline_bubble.py --device0 cpu --device1 cpu
```

## Current GPU Artifact Commands

Refresh the current measured artifacts:

```bash
bash scripts/run_baseline_1gpu.sh --device cuda:0 --output results/baseline_1gpu.csv
bash scripts/run_baseline_pp2.sh --device0 cuda:0 --device1 cuda:1 --output results/baseline_pp2.csv
bash scripts/run_with_uv.sh scripts/merge_baselines.py --input results/baseline_1gpu.csv --input results/baseline_pp2.csv --output results/baseline_gpu.csv
bash scripts/run_with_uv.sh scripts/profile_activations.py --device cuda:0 --output results/activation_breakdown_gpu.csv --figure-output figures/activation_breakdown_gpu.png
bash scripts/run_with_uv.sh scripts/measure_transfer.py --output results/transfer_latency.csv
bash scripts/run_with_uv.sh scripts/profile_pipeline_bubble.py --device0 cuda:0 --device1 cuda:1 --output results/pipeline_bubble.csv
bash scripts/run_with_uv.sh scripts/plan_policy.py --memory-budget-mb 56 --runtime-granularity profile_point --output results/policy_plan.json
bash scripts/run_policy_comparison.sh
```

To include the executable planner-derived runtime policy in the 1-GPU baseline artifact, pass the generated plan to the 1-GPU runner:

```bash
bash scripts/run_baseline_1gpu.sh --device cuda:0 --policy-plan-json results/policy_plan.json --output results/baseline_gpu.csv
```

This adds a measured `planned_selective_recompute` row alongside `save_all` and `full_layer_recompute`. The current runtime path maps supported non-`save` planner entries to profile-point attention checkpointing and per-layer FFN checkpointing. The planner force-saves unsupported runtime points, so current profile-point plans should report `unsupported_entries=[]` in benchmark notes.

To include the current uniform saved-tensor CPU-offload row, add `--include-uniform-offload`:

```bash
bash scripts/run_baseline_1gpu.sh --device cuda:1 --include-uniform-offload --output /tmp/d1_uniform_offload.csv
```

This row uses PyTorch `saved_tensors_hooks` to move CUDA tensors saved for backward to pinned CPU memory and fetch them during backward. It is a uniform baseline, not a planner-selected per-submodule offload path.

To compare the legacy hook path against the dedicated-stream variant:

```bash
bash scripts/run_baseline_1gpu.sh --device cuda:0 --include-stream-offload --output /tmp/d1_stream_offload.csv
```

For targeted scaling rows without running a full sweep, use `--policies` and `--sweep-values`:

```bash
bash scripts/run_with_uv.sh scripts/run_scaling_sweep.py \
  --sweep seq --sweep-values 4096 \
  --policies full_layer_recompute,uniform_offload_hooks,uniform_offload_streams \
  --device cuda:0 --repeats 1 --warmup-steps 0 --steps 1 \
  --output results/selective_scaling/offload_stream_comparison_seq4096.csv
```

Current result: `uniform_offload_streams` is only marginally faster than `uniform_offload_hooks` at `seq=4096` and remains about `16.9x` slower than `full_layer_recompute` in the matched repeated run. See `docs/offload_runtime_findings.md`.

The checked-in `56 MB` plan currently has `23 save`, `11 recompute`, and `0 offload`, and exercises the profile-point runtime path. To test an unreachable tight budget, generate a temporary `32 MB` plan:

```bash
bash scripts/run_with_uv.sh scripts/plan_policy.py --memory-budget-mb 32 --output /tmp/d1_policy_plan_32mb.json
bash scripts/run_baseline_1gpu.sh --device cuda:1 --policy-plan-json /tmp/d1_policy_plan_32mb.json --output /tmp/d1_runtime_policy_baseline_cuda1_32mb.csv
bash scripts/run_with_uv.sh scripts/compare_policies.py --baseline-csv /tmp/d1_runtime_policy_baseline_cuda1_32mb.csv --policy-plan-json /tmp/d1_policy_plan_32mb.json --output /tmp/d1_policy_comparison_cuda1_32mb.csv
```

Older 2026-05-15 smoke artifacts used an earlier layer-level runtime and should be treated as historical only. New profile-point runs should inspect `checkpoint_qkv_projection_layers=[...]`, `checkpoint_attention_core_layers=[...]`, `checkpoint_attention_projection_layers=[...]`, `checkpoint_ffn_layers=[...]`, and `unsupported_entries=[]`.

To generate a reachable plan that preserves supported profile-point runtime decisions, use:

```bash
bash scripts/run_with_uv.sh scripts/plan_policy.py --memory-budget-mb 56 --runtime-granularity profile_point --output /tmp/d1_policy_plan_56mb_profile_point.json
bash scripts/run_baseline_1gpu.sh --device cuda:1 --policy-plan-json /tmp/d1_policy_plan_56mb_profile_point.json --output /tmp/d1_runtime_policy_baseline_cuda1_56mb_profile_point.csv
bash scripts/run_with_uv.sh scripts/compare_policies.py --baseline-csv /tmp/d1_runtime_policy_baseline_cuda1_56mb_profile_point.csv --policy-plan-json /tmp/d1_policy_plan_56mb_profile_point.json --output /tmp/d1_policy_comparison_cuda1_56mb_profile_point.csv
```

Inspect the measured runtime row for `checkpoint_qkv_projection_layers=[...]`, `checkpoint_attention_core_layers=[...]`, `checkpoint_attention_projection_layers=[...]`, `checkpoint_ffn_layers=[...]`, and `unsupported_entries=[]`. Supported attention decisions execute at QKV/core/output-projection granularity; `ffn_intermediate` and `ffn_output` are selected as one FFN runtime unit per layer.

To generate a plan aligned with the coarser attention/FFN runtime granularity, add:

```bash
bash scripts/run_with_uv.sh scripts/plan_policy.py --memory-budget-mb 32 --runtime-granularity attention_ffn --output /tmp/d1_policy_plan_32mb_attention_ffn.json
bash scripts/run_baseline_1gpu.sh --device cuda:1 --policy-plan-json /tmp/d1_policy_plan_32mb_attention_ffn.json --output /tmp/d1_runtime_policy_baseline_cuda1_32mb_attention_ffn.csv
bash scripts/run_with_uv.sh scripts/compare_policies.py --baseline-csv /tmp/d1_runtime_policy_baseline_cuda1_32mb_attention_ffn.csv --policy-plan-json /tmp/d1_policy_plan_32mb_attention_ffn.json --output /tmp/d1_policy_comparison_cuda1_32mb_attention_ffn.csv
```

The older attention/FFN grouped mode is still useful as a coarse comparison, but the checked-in planner path now uses profile-point runtime units.

To include grouped coarse baselines in the same 1-GPU run, add `--include-grouped-recompute`:

```bash
bash scripts/run_baseline_1gpu.sh --device cuda:1 --include-grouped-recompute --policy-plan-json /tmp/d1_policy_plan_32mb_attention_ffn.json --output /tmp/d1_grouped_baselines_cuda1_32mb_attention_ffn.csv
bash scripts/run_with_uv.sh scripts/compare_policies.py --baseline-csv /tmp/d1_grouped_baselines_cuda1_32mb_attention_ffn.csv --policy-plan-json /tmp/d1_policy_plan_32mb_attention_ffn.json --output /tmp/d1_grouped_policy_comparison_cuda1_32mb_attention_ffn.csv
```

The checked-in grouped run reports current coarse rows in `results/baseline_1gpu.csv`; use that file rather than older `/tmp` smoke artifacts when discussing current numbers.

## Scaling Sweep

Validate the run matrix without launching benchmarks:

```bash
bash scripts/run_with_uv.sh scripts/run_scaling_sweep.py --sweep seq --dry-run
```

Run a sweep when the GPU is free:

```bash
bash scripts/run_with_uv.sh scripts/run_scaling_sweep.py --sweep seq --device cuda:1 --output results/scaling_sweep_seq.csv
bash scripts/run_with_uv.sh scripts/run_scaling_sweep.py --sweep layers --device cuda:1 --output results/scaling_sweep_layers.csv
bash scripts/run_with_uv.sh scripts/run_scaling_sweep.py --sweep hidden --device cuda:1 --output results/scaling_sweep_hidden.csv
```

The sweep uses subprocess isolation per `(config, policy, repeat)` and writes OOMs or subprocess failures as rows so the sweep can continue.

## If Only One GPU Is Available

Use one GPU to de-risk runtime policy execution and produce a better mentor demo. This path can validate measured selective recompute and 1-GPU memory-throughput behavior; it cannot replace 2-GPU pipeline-bubble evidence.

Recommended 1-GPU queue:

```bash
bash scripts/run_baseline_1gpu.sh --device cuda:0 --output results/baseline_1gpu.csv
bash scripts/run_with_uv.sh scripts/profile_activations.py --device cuda:0 --output results/activation_breakdown_gpu.csv --figure-output figures/activation_breakdown_gpu.png
bash scripts/run_with_uv.sh scripts/plan_policy.py --memory-budget-mb 32 --runtime-granularity attention_ffn --output /tmp/d1_policy_plan_32mb_attention_ffn.json
bash scripts/run_baseline_1gpu.sh --device cuda:0 --include-grouped-recompute --policy-plan-json /tmp/d1_policy_plan_32mb_attention_ffn.json --output /tmp/d1_runtime_policy_baseline_1gpu_32mb_attention_ffn.csv
bash scripts/run_with_uv.sh scripts/compare_policies.py --baseline-csv /tmp/d1_runtime_policy_baseline_1gpu_32mb_attention_ffn.csv --policy-plan-json /tmp/d1_policy_plan_32mb_attention_ffn.json --output /tmp/d1_policy_comparison_1gpu_32mb_attention_ffn.csv
```

For a demo, inspect the benchmark notes in the measured runtime CSV and confirm the plan produced non-empty `checkpoint_qkv_projection_layers`, `checkpoint_attention_core_layers`, `checkpoint_attention_projection_layers`, or `checkpoint_ffn_layers`. If a tight plan produces no checkpointed subgraphs, the budget may be below the forced-save activation floor; use a reachable budget such as `56 MB`.

Useful 1-GPU development targets:

- measured `planned_selective_recompute` row in the comparison artifact
- measured selective attention/FFN checkpointing behavior
- sequence-length or layer-count scaling on `cuda:0`
- pinned-memory H2D/D2H offload microbenchmarks, clearly labeled as single-GPU transfer evidence
- a short external summary separating 1-GPU evidence from remaining 2-GPU claims

## When The Machine Is Free

If the goal is to refresh the planner input/output chain, run these in order:

```bash
bash scripts/run_with_uv.sh scripts/profile_activations.py --device cuda:0 --output results/activation_breakdown_gpu.csv --figure-output figures/activation_breakdown_gpu.png
bash scripts/run_with_uv.sh scripts/measure_transfer.py --output results/transfer_latency.csv
bash scripts/run_with_uv.sh scripts/profile_pipeline_bubble.py --device0 cuda:0 --device1 cuda:1 --output results/pipeline_bubble.csv
bash scripts/run_with_uv.sh scripts/plan_policy.py --memory-budget-mb 56 --runtime-granularity profile_point --output results/policy_plan.json
bash scripts/run_policy_comparison.sh
```

If you also want to refresh the baselines in the same GPU window, run these first:

```bash
bash scripts/run_baseline_1gpu.sh --device cuda:0 --output results/baseline_1gpu.csv
bash scripts/run_baseline_pp2.sh --device0 cuda:0 --device1 cuda:1 --output results/baseline_pp2.csv
bash scripts/run_with_uv.sh scripts/merge_baselines.py --input results/baseline_1gpu.csv --input results/baseline_pp2.csv --output results/baseline_gpu.csv
```

## Next GPU Work Queue

1. Decide whether to use the checked-in `56 MB` runtime-unit plan or a temporary budget sweep around the forced-save floor.
2. If using a runtime-smoke plan, generate it to `/tmp` first and confirm at least one profile-point checkpoint set is non-empty.
3. Refresh `baseline_1gpu.csv`, `baseline_pp2.csv`, and merged `baseline_gpu.csv` only after choosing the plan that should be committed as the comparison source.
4. Re-run `scripts/run_policy_comparison.sh`.
5. Use the profile-point runtime path for the next recompute smoke; layernorm/residual hooks and planner-selected per-submodule CPU offload remain separate follow-up work.
