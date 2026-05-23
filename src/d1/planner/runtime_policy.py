from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class SelectiveRecomputePolicy:
    config_id: str
    checkpoint_attention_layer_ids: frozenset[int]
    checkpoint_qkv_projection_layer_ids: frozenset[int]
    checkpoint_attention_core_layer_ids: frozenset[int]
    checkpoint_attention_projection_layer_ids: frozenset[int]
    checkpoint_ffn_layer_ids: frozenset[int]
    checkpoint_layer_ids: frozenset[int]
    unsupported_entries: tuple[str, ...]


ATTENTION_PROFILE_POINTS = frozenset(
    {
        "qkv_projection_output",
        "attention_output",
        "attention_projection_output",
    }
)
QKV_PROJECTION_PROFILE_POINTS = frozenset({"qkv_projection_output"})
ATTENTION_CORE_PROFILE_POINTS = frozenset({"attention_output"})
ATTENTION_PROJECTION_PROFILE_POINTS = frozenset({"attention_projection_output"})
FFN_PROFILE_POINTS = frozenset({"ffn_intermediate", "ffn_output"})
UNSUPPORTED_PROFILE_POINTS = frozenset(
    {
        "layernorm_input",
        "residual_output",
    }
)


def load_selective_recompute_policy(path: Path) -> SelectiveRecomputePolicy:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise ValueError("policy plan json must contain an object")

    config_id = str(payload.get("config_id", "unknown"))
    raw_policy = payload.get("policy")
    if not isinstance(raw_policy, list):
        raise ValueError("policy plan must include a list under 'policy'")

    checkpoint_attention_layer_ids: set[int] = set()
    checkpoint_qkv_projection_layer_ids: set[int] = set()
    checkpoint_attention_core_layer_ids: set[int] = set()
    checkpoint_attention_projection_layer_ids: set[int] = set()
    checkpoint_ffn_layer_ids: set[int] = set()
    unsupported_entries: list[str] = []
    for entry in raw_policy:
        if not isinstance(entry, dict):
            raise ValueError("policy entries must be objects")
        action = str(entry.get("action", "save"))
        if action == "save":
            continue
        layer_id = int(entry["layer_id"])
        submodule_name = str(entry.get("submodule_name", "unknown"))
        if layer_id < 0:
            unsupported_entries.append(f"{layer_id}:{submodule_name}:{action}")
            continue
        if submodule_name in ATTENTION_PROFILE_POINTS:
            checkpoint_attention_layer_ids.add(layer_id)
            if submodule_name in QKV_PROJECTION_PROFILE_POINTS:
                checkpoint_qkv_projection_layer_ids.add(layer_id)
            elif submodule_name in ATTENTION_CORE_PROFILE_POINTS:
                checkpoint_attention_core_layer_ids.add(layer_id)
            elif submodule_name in ATTENTION_PROJECTION_PROFILE_POINTS:
                checkpoint_attention_projection_layer_ids.add(layer_id)
        elif submodule_name in FFN_PROFILE_POINTS:
            checkpoint_ffn_layer_ids.add(layer_id)
        elif submodule_name in UNSUPPORTED_PROFILE_POINTS:
            unsupported_entries.append(f"{layer_id}:{submodule_name}:{action}")
        else:
            unsupported_entries.append(f"{layer_id}:{submodule_name}:{action}")

    checkpoint_layer_ids = checkpoint_attention_layer_ids | checkpoint_ffn_layer_ids

    return SelectiveRecomputePolicy(
        config_id=config_id,
        checkpoint_attention_layer_ids=frozenset(checkpoint_attention_layer_ids),
        checkpoint_qkv_projection_layer_ids=frozenset(checkpoint_qkv_projection_layer_ids),
        checkpoint_attention_core_layer_ids=frozenset(checkpoint_attention_core_layer_ids),
        checkpoint_attention_projection_layer_ids=frozenset(checkpoint_attention_projection_layer_ids),
        checkpoint_ffn_layer_ids=frozenset(checkpoint_ffn_layer_ids),
        checkpoint_layer_ids=frozenset(checkpoint_layer_ids),
        unsupported_entries=tuple(unsupported_entries),
    )
