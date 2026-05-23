# Offload Runtime Findings — 2026-05-21

Status: `PROCEED with revised pitch`.

## What Changed

- Added explicit benchmark policy names:
  - `uniform_offload_hooks`: existing PyTorch `saved_tensors_hooks` path.
  - `uniform_offload_streams`: saved-tensor offload using a dedicated CUDA stream and explicit event handoff.
- Kept `uniform_offload` as the legacy alias for the hook path.
- Added `scripts/run_scaling_sweep.py --policies` and `--sweep-values` so targeted policies can be measured without running the full sweep.
- Added runtime-backed selective recompute rows for representative scaling points.

## Key Measurements

OOM-pressure sequence config, `layers=8`, `hidden=1024`, `seq=4096`, `batch=4`, `cuda:0`, `warmup=1`, `steps=3`, `repeats=3`:

| Policy | Step time | Peak GPU memory | Notes |
|---|---:|---:|---|
| `full_layer_recompute` | `1976.97 +/- 6.98 ms` | `15619.80 MB` | 3-repeat matched coarse recompute baseline, stderr |
| `planned_selective_recompute` | `1936.38 +/- 4.32 ms` | `17157.80 MB` | 3-repeat mean, stderr, runtime-backed selective recompute |
| `uniform_offload_hooks` | `35158.09 +/- 184.71 ms` | `14963.64 MB` | 3-repeat mean, stderr |
| `uniform_offload_streams` | `33461.31 +/- 4.82 ms` | `14963.64 MB` | 3-repeat mean, stderr |

The stream/event path is only about `4.8%` faster than the hook path in this repeated run and remains about `16.9x` slower than full-layer recompute. This resolves the immediate question: simply putting saved-tensor offload copies on a dedicated CUDA stream is not enough to make uniform offload competitive.

The missing selective-recompute row is now closed: at the same `seq=4096` OOM-pressure config, `planned_selective_recompute` runs in `1936.38 ms/step` across three repeats. The matched three-repeat `full_layer_recompute` row is `1976.97 ms/step`, so selective recompute is `2.1%` faster in this run. It uses more peak allocator memory than full-layer recompute (`17157.80 MB` vs `15619.80 MB`) but remains executable where `save_all` OOMs. The honest framing is Pareto-middle, not dominance: selective recompute trades about `9.8%` more memory for about `2.1%` less step time relative to full-layer recompute.

Targeted selective recompute scaling rows, `cuda:0`, `warmup=1`, `steps=3`:

| Sweep point | Plan budget | Action mix | Step time | Peak GPU memory |
|---|---:|---|---:|---:|
| `seq=2048` | `3500 MB` | `48 save / 18 recompute / 0 offload` | `707.50 ms` | `12886.72 MB` |
| `seq=4096` | `56 MB` | `26 save / 40 recompute / 0 offload` | `1936.38 ms` | `17157.80 MB` |
| `layers=16` | `3500 MB` | `115 save / 15 recompute / 0 offload` | `512.24 ms` | `13174.45 MB` |
| `hidden=1024` | `1800 MB` | `50 save / 16 recompute / 0 offload` | `311.22 ms` | `7748.73 MB` |

These rows show that selective recompute now runs at non-toy scaling points. The planner still selects recompute, not offload, under the measured transfer and bubble costs.

## Nsys Status

Fresh reports were generated under `results/nsys/`, including `uniform_offload_streams_cuda0.nsys-rep` and `uniform_offload_streams_cuda0.sqlite`.

The export step succeeds, but CLI analysis still reports non-fatal importer errors, and the decoded SQLite GPU trace is incomplete for overlap proof: the `cuda:0` stream-offload trace contains only one decoded memcpy event even though benchmark notes report `200` offloaded tensors and `371.64 MB`. Treat these traces as captured artifacts, not as proof of compute/copy overlap.

The empirical timing is enough to avoid a positive overlap claim. The repeated hook-offload run reports `157730.54 MB` offloaded across three measured steps, or about `52.58 GB/step`; at `35158.09 ms/step`, that implies only about `1.5 GB/s` effective host-transfer throughput including hook/request overhead. That arithmetic is consistent with synchronous saved-tensor fetches dominating the step, not with copies being hidden inside pipeline bubbles.

## Interpretation

The negative result is now sharper:

- Naive uniform CPU offload via saved-tensor hooks is catastrophic in the OOM-pressure regime.
- A dedicated stream/event variant does not materially change the outcome because autograd still requests saved tensors synchronously during backward.
- The current `cuda/batched_activation_copy.cu` file is a pack/unpack component, not an end-to-end autograd offload runtime. It should not be described as measured in the offload rows above.
- Integrating `cuda/batched_activation_copy.cu` into an end-to-end autograd offload runtime remains future work.
- The defensible pitch is that workstation-scale CPU offload needs a more structured lifecycle than saved-tensor hooks provide; current measured policy value is in selective recompute, not offload.
