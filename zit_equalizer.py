import re
import torch

# 30 layers for Z Image Turbo (indices 0..29)
TOTAL_LAYERS = 30
FACE_LAYERS_RANGE = range(19, 25)  # Layers 19..24 inclusive

# Layer widget names without any postfixes
LAYER_WIDGET_NAMES = [
    f"layer_{i:02d}" for i in range(TOTAL_LAYERS)
]


def extract_layer_index(key) -> int | None:
    """Extracts the layer index (0..29) from the tensor key of the model or LoRA."""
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
    """Snaps the value to the nearest multiple of 0.5 within a specified margin."""
    target = round(val * 2.0) / 2.0
    if abs(val - target) <= margin:
        return target
    return val


class ZIT_LoRA_Equalizer:
    @classmethod
    def INPUT_TYPES(s):
        inputs = {
            "required": {
                "lora": ("LORA_MODEL",),
                "preset": (
                    ["Custom", "All On", "All Off", "Face"],
                    {"default": "All On"}
                ),
            }
        }

        # 30 layer sliders with range [-2.0..2.0]
        for name in LAYER_WIDGET_NAMES:
            inputs["required"][name] = (
                "FLOAT",
                {
                    "default": 1.0,
                    "min": -2.0,
                    "max": 2.0,
                    "step": 0.05,
                    "round": 0.01,
                    "display": "slider",
                }
            )
        return inputs

    RETURN_TYPES = ("LORA_MODEL",)
    RETURN_NAMES = ("lora",)
    FUNCTION = "apply_equalizer"
    CATEGORY = "advanced/loaders/Trolljump"

    def apply_equalizer(self, lora, preset, **kwargs):
        # Fallback for empty input
        lora = lora or {}
        if not lora:
            return ({},)

        # Calculate weights based on the selected preset
        if preset == "All On":
            weights = [1.0] * TOTAL_LAYERS
        elif preset == "All Off":
            weights = [0.0] * TOTAL_LAYERS
        elif preset == "Face":
            weights = [1.0 if i in FACE_LAYERS_RANGE else 0.0 for i in range(TOTAL_LAYERS)]
        else:  # "Custom"
            weights = []
            for name in LAYER_WIDGET_NAMES:
                val = float(kwargs.get(name, 1.0))
                weights.append(snap_to_half(val))

        # -----------------------------------------------------------
        # Build the modified LoRA state dict
        # -----------------------------------------------------------
        scaled_lora_data = {}
        for k, v in lora.items():
            layer_idx = extract_layer_index(k)
            
            # Determine the effective strength for this specific tensor
            if layer_idx is not None:
                w = weights[layer_idx]
            else:
                # Non-block tensors (embeddings, etc.)
                w = 0.0 if preset in ("All Off", "Face") else 1.0
            
            # Skip saving zero-strength tensors (pruning)
            if abs(w) < 1e-6:
                continue

            if isinstance(v, torch.Tensor):
                # Scale only the 'up' matrices (or 'lora_B') to bake strength properly
                if 'lora_up' in k or 'lora_B' in k:
                    scaled_lora_data[k] = v * w
                else:
                    scaled_lora_data[k] = v.clone()
            else:
                scaled_lora_data[k] = v

        return (scaled_lora_data,)