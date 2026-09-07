import os
import re
import collections
import torch
import folder_paths
import comfy.utils
import comfy.lora
import comfy.sd

# 30 layers for Z Image Turbo (indices 0..29)
TOTAL_LAYERS = 30
FACE_LAYERS_RANGE = range(19, 25)  # Layers 19..24 inclusive

# Layer widget names without any postfixes
LAYER_WIDGET_NAMES = [
    f"layer_{i:02d}" for i in range(TOTAL_LAYERS)
]


def extract_layer_index(key) -> int | None:
    """Extracts the layer index (0..29) from the tensor key of the model or LoRA."""
    # If the key is a tuple (standard ModelPatcher format in current ComfyUI),
    # take the target tensor name from the first element or join them.
    if isinstance(key, tuple):
        key_str = key[0] if (len(key) > 0 and isinstance(key[0], str)) else " ".join(str(x) for x in key)
    elif isinstance(key, str):
        key_str = key
    else:
        key_str = str(key)

    # Search for standard DiT/Transformer block patterns
    match = re.search(
        r'(?:transformer_blocks|double_blocks|single_blocks|joint_blocks|layers|blocks|blk)[\._](\d+)',
        key_str,
        re.IGNORECASE
    )
    if match:
        idx = int(match.group(1))
        if 0 <= idx < TOTAL_LAYERS:
            return idx

    # Fallback search for a number surrounded by dots (e.g., .19.)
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


class ZITLoraEqualizer:
    @classmethod
    def INPUT_TYPES(s):
        inputs = {
            "required": {
                "model": ("MODEL",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength_model": (
                    "FLOAT",
                    {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05, "display": "slider"}
                ),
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

    RETURN_TYPES = ("MODEL", "LORA",)
    RETURN_NAMES = ("model", "lora",)
    FUNCTION = "apply_equalizer"
    CATEGORY = "advanced/loaders/Trolljump"

    def apply_equalizer(self, model, lora_name, strength_model, preset, **kwargs):
        # Snap the main strength to nearest 0.5 multiple
        strength_model = snap_to_half(strength_model)

        # If strength is zero or no LoRA is selected, return the original model and an empty dict
        if abs(strength_model) < 1e-6 or not lora_name:
            return (model, {})

        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        lora_data = comfy.utils.load_torch_file(lora_path, safe_load=True)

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
        # 1. Apply the equalizer to the ComfyUI Model (Runtime patching)
        # -----------------------------------------------------------
        key_map = {}
        if model is not None:
            key_map = comfy.lora.model_lora_keys_unet(model.model, key_map)

        loaded_patches = comfy.lora.load_lora(lora_data, key_map)
        
        # Group patches by effective strength (reduces overhead of micro-calls to add_patches)
        strength_groups = collections.defaultdict(dict)

        for key, patch_val in loaded_patches.items():
            layer_idx = extract_layer_index(key)
            if layer_idx is not None:
                eff_strength = strength_model * weights[layer_idx]
            else:
                # Non-block tensors (embeddings, final projections, etc.)
                eff_strength = 0.0 if preset in ("All Off", "Face") else strength_model

            if abs(eff_strength) > 1e-6:
                # Round the group key to merge close float values safely
                group_key = round(eff_strength, 6)
                strength_groups[group_key][key] = patch_val

        # Clone the model and apply patches
        new_model = model.clone()
        for group_strength, patches in strength_groups.items():
            new_model.add_patches(patches, strength_patch=group_strength)

        # -----------------------------------------------------------
        # 2. Build the modified LoRA state dict for the 'lora' output pin
        # -----------------------------------------------------------
        scaled_lora_data = {}
        for k, v in lora_data.items():
            layer_idx = extract_layer_index(k)
            
            # Determine the effective strength for this specific tensor
            if layer_idx is not None:
                w = weights[layer_idx]
            else:
                w = 0.0 if preset in ("All Off", "Face") else 1.0
            
            eff_strength = strength_model * w

            # Skip saving zero-strength tensors (acts like a prune for unused layers)
            if abs(eff_strength) < 1e-6:
                continue

            if isinstance(v, torch.Tensor):
                # Scale only the 'up' matrices (or 'lora_B') to bake strength properly
                if 'lora_up' in k or 'lora_B' in k:
                    scaled_lora_data[k] = v * eff_strength
                else:
                    scaled_lora_data[k] = v.clone()
            else:
                scaled_lora_data[k] = v

        return (new_model, scaled_lora_data)