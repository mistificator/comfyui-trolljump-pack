import os
import re
import torch

TOTAL_LAYERS = 30

LAYER_WIDGET_NAMES = [
    f"layer_{i:02d}" for i in range(TOTAL_LAYERS)
]

def extract_layer_index(key) -> int | None:
    if isinstance(key, tuple):
        key_str = key[0] if (len(key) > 0 and isinstance(key[0], str)) else " ".join(str(x) for x in key)
    elif isinstance(key, str):
        key_str = key
    else:
        key_str = str(key)

    match = re.search(
        r'(?:transformer_blocks|double_blocks|single_blocks|joint_blocks|layers|blocks|blk)[\._](\d+)',
        key_str,
        re.IGNORECASE
    )
    if match:
        idx = int(match.group(1))
        if 0 <= idx < TOTAL_LAYERS:
            return idx

    match = re.search(r'\.(\d+)\.', key_str)
    if match:
        idx = int(match.group(1))
        if 0 <= idx < TOTAL_LAYERS:
            return idx

    return None

def snap_to_half(val: float, margin: float = 0.03) -> float:
    target = round(val * 2.0) / 2.0
    if abs(val - target) <= margin:
        return target
    return val

class ZIT_LoRA_Mixer:
    @classmethod
    def INPUT_TYPES(s):
        inputs = {
            "required": {
                "lora_1": ("LORA_MODEL",),
                "lora_2": ("LORA_MODEL",),
                "preset": (
                    ["Custom", "All to 1", "All to 2", "Average", "Interleave 1-2", "Interleave 2-1"],
                    {"default": "Average"}
                ),
            }
        }
        for name in LAYER_WIDGET_NAMES:
            inputs["required"][name] = (
                "FLOAT",
                {
                    "default": 1.5,
                    "min": 1.0,
                    "max": 2.0,
                    "step": 0.05,
                    "round": 0.01,
                    "display": "slider",
                }
            )
        return inputs

    RETURN_TYPES = ("LORA_MODEL",)
    RETURN_NAMES = ("lora",)
    FUNCTION = "mix_loras"
    CATEGORY = "advanced/loaders/Trolljump"

    def mix_loras(self, lora_1, lora_2, preset, **kwargs):
        lora_1 = lora_1 or {}
        lora_2 = lora_2 or {}

        if preset == "All to 1":
            weights = [1.0] * TOTAL_LAYERS
        elif preset == "All to 2":
            weights = [2.0] * TOTAL_LAYERS
        elif preset == "Average":
            weights = [1.5] * TOTAL_LAYERS
        elif preset == "Interleave 1-2":
            weights = [1.0 if i % 2 == 0 else 2.0 for i in range(TOTAL_LAYERS)]
        elif preset == "Interleave 2-1":
            weights = [2.0 if i % 2 == 0 else 1.0 for i in range(TOTAL_LAYERS)]
        else:
            weights = []
            for name in LAYER_WIDGET_NAMES:
                val = float(kwargs.get(name, 1.5))
                weights.append(snap_to_half(val))

        avg_weight = sum(weights) / TOTAL_LAYERS
        mixed_lora = {}
        all_keys = set(lora_1.keys()).union(set(lora_2.keys()))

        for k in all_keys:
            layer_idx = extract_layer_index(k)
            slider_val = weights[layer_idx] if layer_idx is not None else avg_weight
            
            # W1 decays from 1.0 down to 0.0 as slider goes 1.0 -> 2.0
            w1 = 2.0 - slider_val
            # W2 grows from 0.0 up to 1.0 as slider goes 1.0 -> 2.0
            w2 = slider_val - 1.0

            t1 = lora_1.get(k)
            t2 = lora_2.get(k)

            # Helper for scaling only 'up'/'B' matrices to prevent exponential decay
            def apply_weight(t, w):
                if isinstance(t, torch.Tensor):
                    if 'lora_up' in k or 'lora_B' in k:
                        return t * w
                    return t.clone()
                return t

            if t1 is not None and t2 is not None:
                if isinstance(t1, torch.Tensor) and isinstance(t2, torch.Tensor):
                    if t1.shape == t2.shape:
                        # "Honest" linear mixing for same rank tensors
                        mixed_lora[k] = (t1 * w1) + (t2 * w2)
                    else:
                        # Mismatched ranks: hard switch at 1.5
                        if slider_val <= 1.5:
                            if abs(w1) > 1e-6:
                                mixed_lora[k] = apply_weight(t1, w1)
                        else:
                            if abs(w2) > 1e-6:
                                mixed_lora[k] = apply_weight(t2, w2)
                else:
                    mixed_lora[k] = t1 if slider_val <= 1.5 else t2
            
            # Handling unique tensors (missing in one of the LoRAs)
            elif t1 is not None:
                if abs(w1) > 1e-6:
                    mixed_lora[k] = apply_weight(t1, w1)
                
            elif t2 is not None:
                if abs(w2) > 1e-6:
                    mixed_lora[k] = apply_weight(t2, w2)

        return (mixed_lora,)