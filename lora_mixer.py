import json
from typing import Any, Dict, List

import torch

from .lora_equalizer import (
    NON_BLOCK_NAME,
    classify_key_to_block,
    extract_sublayer_name,
    is_scalable_lora_key,
    key_to_str,
    resolve_architecture_and_blocks,
)
from .model_arch_detector import MODEL_TYPE_CHOICES


def parse_mixer_weights_json(
    raw_json: str,
    blocks: List[Dict[str, str]],
) -> Dict[str, float]:
    """
    Parses serialized block_weights JSON into {block_name: w1} where w1 in [0.0, 1.0]
    is the LoRA 1 share (blue left segment) and w2 = 1.0 - w1 is the LoRA 2 share (orange right segment).
    Automatically migrates legacy [1.0 .. 2.0] mixer payloads.
    """
    result = {b["name"]: 0.5 for b in blocks}
    if not raw_json or not isinstance(raw_json, str):
        return result

    try:
        parsed = json.loads(raw_json)
    except Exception:
        return result

    is_l1_ratio = isinstance(parsed, dict) and parsed.get("scale") == "l1_ratio"

    if isinstance(parsed, dict) and isinstance(parsed.get("weights"), dict):
        src = parsed["weights"]
    elif isinstance(parsed, dict):
        src = parsed
    elif isinstance(parsed, list):
        nums = []
        for val in parsed:
            try:
                nums.append(float(val))
            except (TypeError, ValueError):
                nums.append(None)
        is_legacy = (not is_l1_ratio) and any(v is not None and v > 1.0 for v in nums)
        for i, val in enumerate(nums):
            if i < len(blocks) and val is not None:
                w1 = (2.0 - val) if is_legacy else val
                result[blocks[i]["name"]] = max(0.0, min(1.0, w1))
        return result
    else:
        return result

    numeric_vals: Dict[str, float] = {}
    for b in blocks:
        name = b["name"]
        if name in src:
            try:
                numeric_vals[name] = float(src[name])
            except (TypeError, ValueError):
                pass

    is_legacy = (not is_l1_ratio) and any(v > 1.0 for v in numeric_vals.values())

    for name, val in numeric_vals.items():
        w1 = (2.0 - val) if is_legacy else val
        result[name] = max(0.0, min(1.0, w1))

    return result


class LoRA_Mixer:
    """Universal architecture-aware LoRA block mixer."""

    PRESETS = [
        "Custom",
        "All to 1",
        "All to 2",
        "Average",
        "Interleave 1-2",
        "Interleave 2-1",
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lora_1": ("LORA_MODEL",),
                "lora_2": ("LORA_MODEL",),
                "model_type": (MODEL_TYPE_CHOICES, {"default": "Auto"}),
                "preset": (cls.PRESETS, {"default": "Average"}),
                "block_weights": ("STRING", {"default": "{}", "multiline": False}),
            },
            "optional": {
                "model": ("MODEL",),
            },
        }

    RETURN_TYPES = ("LORA_MODEL",)
    RETURN_NAMES = ("lora",)
    FUNCTION = "mix_loras"
    CATEGORY = "advanced/loaders/Trolljump"

    def mix_loras(self, lora_1, lora_2, model_type, preset, block_weights="{}", model=None):
        lora_1 = lora_1 or {}
        lora_2 = lora_2 or {}
        all_keys = set(lora_1.keys()).union(set(lora_2.keys()))
        if not all_keys:
            return {"ui": {"meta": []}, "result": ({},)}

        arch_info, blocks = resolve_architecture_and_blocks(
            all_keys,
            model_type=model_type,
            model=model,
        )
        valid_names = {b["name"] for b in blocks}

        # Effective per-block LoRA 1 share w1 in [0.0 .. 1.0] (LoRA 2 share is 1.0 - w1)
        main_blocks = [b for b in blocks if b["name"] != NON_BLOCK_NAME]
        if preset == "All to 1":
            weights_map = {b["name"]: 1.0 for b in blocks}
        elif preset == "All to 2":
            weights_map = {b["name"]: 0.0 for b in blocks}
        elif preset == "Average":
            weights_map = {b["name"]: 0.5 for b in blocks}
        elif preset == "Interleave 1-2":
            weights_map = {
                b["name"]: (1.0 if idx % 2 == 0 else 0.0)
                for idx, b in enumerate(main_blocks)
            }
            weights_map[NON_BLOCK_NAME] = 0.5
        elif preset == "Interleave 2-1":
            weights_map = {
                b["name"]: (0.0 if idx % 2 == 0 else 1.0)
                for idx, b in enumerate(main_blocks)
            }
            weights_map[NON_BLOCK_NAME] = 0.5
        else:  # "Custom"
            weights_map = parse_mixer_weights_json(block_weights, blocks)

        mixed_lora: Dict[Any, Any] = {}
        count_1: Dict[str, int] = {b["name"]: 0 for b in blocks}
        count_2: Dict[str, int] = {b["name"]: 0 for b in blocks}
        sublayers: Dict[str, List[str]] = {b["name"]: [] for b in blocks}
        sublayer_sets: Dict[str, set] = {b["name"]: set() for b in blocks}

        def apply_weight(t: Any, k_str: str, w: float):
            if isinstance(t, torch.Tensor):
                if t.is_floating_point() and is_scalable_lora_key(k_str):
                    return t * w
                return t.clone()
            return t

        for k in all_keys:
            k_str = key_to_str(k)
            blk_name = classify_key_to_block(k_str, arch_info.arch_id, valid_names)

            t1 = lora_1.get(k)
            t2 = lora_2.get(k)

            if t1 is not None:
                count_1[blk_name] = count_1.get(blk_name, 0) + 1
            if t2 is not None:
                count_2[blk_name] = count_2.get(blk_name, 0) + 1

            sub = extract_sublayer_name(k_str, blk_name)
            if sub not in sublayer_sets[blk_name]:
                sublayer_sets[blk_name].add(sub)
                if len(sublayers[blk_name]) < 8:
                    sublayers[blk_name].append(sub)

            w1 = weights_map.get(blk_name, 0.5)
            w2 = 1.0 - w1

            if t1 is not None and t2 is not None:
                if isinstance(t1, torch.Tensor) and isinstance(t2, torch.Tensor):
                    if w2 < 1e-6:
                        mixed_lora[k] = t1.clone()
                    elif w1 < 1e-6:
                        mixed_lora[k] = t2.clone()
                    elif t1.shape == t2.shape:
                        if t1.is_floating_point() and t2.is_floating_point():
                            t2_aligned = t2.to(device=t1.device, dtype=t1.dtype)
                            mixed_lora[k] = (t1 * w1) + (t2_aligned * w2)
                        else:
                            mixed_lora[k] = t1.clone() if w1 >= 0.5 else t2.clone()
                    else:
                        # Mismatched ranks: switch at 50/50 threshold with proportional decay
                        if w1 >= 0.5:
                            if w1 > 1e-6:
                                mixed_lora[k] = apply_weight(t1, k_str, w1)
                        else:
                            if w2 > 1e-6:
                                mixed_lora[k] = apply_weight(t2, k_str, w2)
                else:
                    mixed_lora[k] = t1 if w1 >= 0.5 else t2

            elif t1 is not None:
                if w1 > 1e-6:
                    mixed_lora[k] = apply_weight(t1, k_str, w1)

            elif t2 is not None:
                if w2 > 1e-6:
                    mixed_lora[k] = apply_weight(t2, k_str, w2)

        ui_blocks = []
        for b in blocks:
            bname = b["name"]
            ui_blocks.append(
                {
                    "name": bname,
                    "label": b["label"],
                    "group": b["group"],
                    "desc": b["desc"],
                    "count_1": count_1.get(bname, 0),
                    "count_2": count_2.get(bname, 0),
                    "total_targets": len(sublayer_sets.get(bname, ())),
                    "targets": sublayers.get(bname, []),
                }
            )

        meta = {
            "scale": "l1_ratio",
            "arch_id": arch_info.arch_id,
            "display_name": arch_info.display_name,
            "confidence": round(float(arch_info.confidence), 2),
            "reason": arch_info.reason,
            "is_manual": bool(arch_info.is_manual_override),
            "preset": preset,
            "weights": weights_map,
            "blocks": ui_blocks,
        }

        return {"ui": {"meta": [meta]}, "result": (mixed_lora,)}