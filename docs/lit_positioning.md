# Literature Positioning

| Prior | What it does | Why D1 is different |
|---|---|---|
| vPipe | Dynamic pipeline partitioning and memory management for pipeline-parallel training. | D1 focuses on activation lifecycle decisions rather than partition search. |
| Fold3D | Joint schedule, communication, and memory trade-off analysis in 3D parallel training. | D1 measures save/recompute/offload choices at Transformer submodule granularity. |
| Yuan ATC 2024 | Pipeline-aware activation offloading to reduce memory pressure. | D1 starts from mixed save/recompute/offload decisions instead of an offload-centric policy. |
| PipeOffload | Activation offload for pipeline-parallel training. | D1 asks whether different Transformer submodules occupy meaningfully different cost regimes. |
| Megatron selective recompute | Selective checkpointing to trade compute for memory. | D1 expands the action space beyond recomputation-only policies. |
