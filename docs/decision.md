# D1 Decision Memo

Updated: 2026-05-21

## Current Decision

**PROCEED with revised pitch.**

There is enough measured signal to continue the project as a workstation-scale runtime-policy study, but the pitch should change. The current evidence does not support "selective offload beats uniform offload." It supports: naive saved-tensor CPU offload is impractical in the OOM-pressure regime, a stream/event variant does not fix it, and selective recompute is the practical runtime policy in this harness.

This is `PROCEED` only under the revised claim. It is not a final offload win and should not be framed as one. The strongest positive runtime row is now `planned_selective_recompute` at `seq=4096`, where `save_all` OOMs and selective recompute effectively ties full-layer recompute in matched repeats.

## Evidence

- The refreshed 1-GPU measured baseline is `save_all 11.43 ms/step`, `full_layer_recompute 14.62 ms/step`, `attention_recompute 12.88 ms/step`, `planned_selective_recompute 13.68 ms/step`, and `uniform_offload 45.65 ms/step`.
- The checked-in planner artifact at `56 MB` has `23 save`, `11 recompute`, and `0 offload`; it exercises the runtime policy.
- The largest profiled activation record is `logits_or_lm_head_output` at `49.08 MB`, but it is runtime-ineligible and forced to `save`.
- The largest repeated block-local profile point is `ffn_intermediate` at `1.00 MB`; `qkv_projection_output` is `0.75 MB`.
- The 2-stage pipeline run estimates a forward bubble of `13.26 ms`, or `22.84%` of sequential forward time.
- Host transfer for large tensors is much slower than GPU-GPU copy in the current measurements. For `256 MB`, `cpu->cuda:0` p50 is `82.54 ms`, while `cuda:0->cuda:1` p50 is `10.33 ms`.
- The runtime policy path now maps supported attention decisions to QKV, attention-core, and attention-projection checkpoint units; `ffn_intermediate` and `ffn_output` map to one FFN checkpoint unit per layer. Residual, layernorm, logits, and other unsupported points are forced to `save`.
- The current `56 MB` profile-point plan selects runtime units `qkv_projection=[1, 2, 3]`, `attention_core=[]`, `attention_projection=[2, 3]`, and `ffn=[1, 2, 3]`.
- The measured runtime row is `planned_selective_recompute 13.68 ms/step` versus `save_all 11.43 ms/step`, `attention_recompute 12.88 ms/step`, and `attention_ffn_recompute 14.73 ms/step`.
- All current 1-GPU rows report the same allocator peak, `627.14 MB`; `results/policy_comparison.csv` now reports this separately from planner saved-activation memory (`55.83 MB` for the selected plan).
- Uniform saved-tensor CPU offload now executes through PyTorch `saved_tensors_hooks`; in the toy baseline it offloads `557.47 MB` across 3 measured steps but slows the step to `45.65 ms`.
- Sequence-length scaling on `cuda:0` shows a useful memory-pressure regime: at `seq=4096`, `save_all` OOMs in all three repeats, `full_layer_recompute` runs at `2279.63 ms/step` and `15619.80 MB`, `attention_ffn_recompute` runs at `2472.68 ms/step` and `17157.80 MB`, and `uniform_offload` runs at `35944.97 ms/step` and `14963.64 MB`.
- Runtime-backed selective recompute now has the missing `seq=4096` row: `planned_selective_recompute` runs at `1936.38 +/- 4.32 ms/step` stderr and `17157.80 MB` across three repeats. The matched follow-up `full_layer_recompute` row is `1976.97 +/- 6.98 ms/step` stderr and `15619.80 MB`, so selective recompute is `2.1%` faster in this three-repeat run while using about `9.8%` more peak allocator memory.
- Layer-count scaling shows `save_all` remains fastest through 32 layers but reaches `26921.15 MB`; `full_layer_recompute` cuts that to `10473.64 MB` at `1208.89 ms/step`, while `uniform_offload` has similar memory to full recompute but costs `14553.95 ms/step`.
- Hidden-size scaling to hidden `2048` shows `save_all` at `877.98 ms/step` and `16880.60 MB`; `attention_recompute` is the best coarse memory/time compromise among recompute policies at `954.99 ms/step` and `13551.87 MB`; `uniform_offload` is `7376.26 ms/step`.
- `nsys` produced `results/nsys/uniform_offload_cuda0.nsys-rep` and `.qdstrm`, but CLI post-processing reported non-fatal importer errors for unknown CUDA runtime API indices. Treat it as a captured trace artifact, not as verified overlap evidence. The empirical fallback is already strong: the repeated hook offload row moves `157730.54 MB` over three measured steps, or about `52.58 GB/step`; at the observed `35.16 s/step`, effective host-transfer throughput is only about `1.5 GB/s`, consistent with copy/request overhead dominating rather than being hidden.
- A follow-up stream/event saved-tensor path was measured at `seq=4096` with `warmup=1`, `steps=3`, and `repeats=3`: repeated means are `uniform_offload_hooks 35158.09 ms`, `uniform_offload_streams 33461.31 ms`, and matched `full_layer_recompute 1976.97 ms`. The stream path is only `4.8%` faster than hooks and remains about `16.9x` slower than recompute.
- Targeted runtime-backed selective-recompute scaling rows now exist for `seq=2048`, `seq=4096`, `layers=16`, and `hidden=1024`; all selected plans chose recompute only, not offload.

## Answers To Goal 9 Questions

1. **Which submodules dominate activation memory?**
   In the current config, the largest single record is logits output, but among repeated block-local points the largest are `ffn_intermediate` and `qkv_projection_output`.

2. **Which submodules are cheap to recompute?**
   The current profiler records sub-millisecond-scale per-profile-point timings for the toy model. The planner now ranks runtime execution units, but the profiler is still not an exact tensor-level backward cost model.

3. **Which submodules are plausible to offload?**
   Uniform saved-tensor offload is executable but not competitive. A dedicated-stream variant does not materially change that result. It reduces peak allocator memory in larger scaling regimes and survives `seq=4096` where `save_all` OOMs, but the measured step-time overhead is too large to support a positive offload claim.

4. **How large are pipeline bubbles in the target setup?**
   The current measured forward bubble estimate is `13.26 ms` for the 2-stage sequential microbatch baseline.

5. **Does transfer latency fit inside those bubbles?**
   GPU-GPU transfer can fit for some sizes; host CPU transfer does not look viable for large tensors in the current toy configuration.

6. **Does per-submodule policy beat block-level policy?**
   It ties/slightly beats block-level recompute for the current selective-recompute runtime in the `seq=4096` OOM-pressure regime: `planned_selective_recompute` is `1936.38 +/- 4.32 ms/step` stderr, matched `full_layer_recompute` is `1976.97 +/- 6.98 ms/step` stderr, and `save_all` OOMs. This is not an offload win, and it does not establish exact tensor-level `save | recompute | offload` execution.

7. **If yes, in what regime?**
   `seq=4096`, `layers=8`, `hidden=1024`, `batch=4`, on one A6000. `save_all` OOMs, `planned_selective_recompute` runs at `1936.38 ms/step`, and matched `full_layer_recompute` runs at `1976.97 ms/step`. This is a Pareto-middle point: selective recompute trades `9.8%` more memory for `2.1%` less step time relative to full-layer recompute, rather than dominating it on both axes.

8. **If no, why not?**
   The current evidence points to four blockers: host transfer dominates, uniform offload fetches too many saved tensors, checkpoint/offload hooks add overhead, and the planner still selects recompute rather than offload under measured transfer/bubble costs.

## What Would Change The Decision

Stay in **PROCEED with revised pitch** while the public claim remains narrow: selective recompute is practical in the measured OOM-pressure workstation regime, while naive saved-tensor offload is not.

Move to **DROP** if planner-selected per-submodule offload and exact hooks still fail to beat coarse recompute after using the new scaling regimes, and CPU offload remains too slow to hide inside pipeline bubbles.

Return to **REFRAME** if follow-up repeats fail to reproduce the selective-recompute advantage at `seq=4096`, or if the story drifts back toward an unsupported offload-win claim.

## Next Non-Conclusion Work

1. Use `figures/followup_oom_regime_policy_bars.png` as the main characterization figure, with `figures/followup_selective_scaling_summary.png` as supplementary context.
2. If continuing implementation, target planner-selected per-submodule offload rather than uniform saved-tensor offload.
3. Integrate `cuda/batched_activation_copy.cu` only as future offload-runtime engineering: the current file is a pack/unpack primitive and has not been measured in the offload rows.
4. Treat `nsys` overlap as unresolved until the report can be inspected in GUI or exported cleanly with a compatible Nsight version.
