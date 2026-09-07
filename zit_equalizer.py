import os
import re
import collections
import folder_paths
import comfy.utils
import comfy.lora
import comfy.sd

# 30 слоев для Z Image Turbo (индексы 0..29)
TOTAL_LAYERS = 30
FACE_LAYERS_RANGE = range(19, 25)  # Слои 19..24 включительно

LAYER_WIDGET_NAMES = [
    f"layer_{i:02d}" + ("_face" if i in FACE_LAYERS_RANGE else "")
    for i in range(TOTAL_LAYERS)
]


def extract_layer_index(key) -> int | None:
    """Извлекает индекс слоя (0..29) из имени ключа тензора модели или LoRA."""
    # Если ключ является кортежем (стандартный формат ModelPatcher в ComfyUI), берем имя целевого тензора из первого элемента или объединяем элементы

    if isinstance(key, tuple):
        key_str = key[0] if (len(key) > 0 and isinstance(key[0], str)) else " ".join(str(x) for x in key)
    elif isinstance(key, str):
        key_str = key
    else:
        key_str = str(key)

    # Поиск стандартных паттернов DiT/Transformer блоков
    match = re.search(
        r'(?:transformer_blocks|double_blocks|single_blocks|joint_blocks|layers|blocks|blk)[\._](\d+)',
        key_str,
        re.IGNORECASE
    )
    if match:
        idx = int(match.group(1))
        if 0 <= idx < TOTAL_LAYERS:
            return idx

    # Резервный поиск числа, обрамленного точками (например, .19.)
    match = re.search(r'\.(\d+)\.', key_str)
    if match:
        idx = int(match.group(1))
        if 0 <= idx < TOTAL_LAYERS:
            return idx

    return None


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

        # 30 слайдеров слоев с диапазоном [-2.0..2.0]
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

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply_equalizer"
    CATEGORY = "advanced/loaders/Trolljump"
    
    def apply_equalizer(self, model, lora_name, strength_model, preset, **kwargs):
        if abs(strength_model) < 1e-6 or not lora_name:
            return (model,)

        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        lora_data = comfy.utils.load_torch_file(lora_path, safe_load=True)

        # Расчет весов в зависимости от пресета
        if preset == "All On":
            weights = [1.0] * TOTAL_LAYERS
        elif preset == "All Off":
            weights = [0.0] * TOTAL_LAYERS
        elif preset == "Face":
            weights = [1.0 if i in FACE_LAYERS_RANGE else 0.0 for i in range(TOTAL_LAYERS)]
        else:  # "Custom"
            weights = [float(kwargs.get(name, 1.0)) for name in LAYER_WIDGET_NAMES]

        # Сопоставление структуры LoRA с целевой моделью
        key_map = {}
        if model is not None:
            key_map = comfy.lora.model_lora_keys_unet(model.model, key_map)

        loaded_patches = comfy.lora.load_lora(lora_data, key_map)
        if not loaded_patches:
            return (model,)

        # Группировка патчей по эффективной силе (устраняет микро-вызовы add_patches)
        strength_groups = collections.defaultdict(dict)

        for key, patch_val in loaded_patches.items():
            layer_idx = extract_layer_index(key)
            if layer_idx is not None:
                eff_strength = strength_model * weights[layer_idx]
            else:
                # Внеблочные тензоры (эмбеддинги, финальные проекции)
                eff_strength = 0.0 if preset in ("All Off", "Face") else strength_model

            if abs(eff_strength) > 1e-6:
                # Округляем ключ группы для слияния близких float
                group_key = round(eff_strength, 6)
                strength_groups[group_key][key] = patch_val

        # Клонирование модели и наложение патчей
        new_model = model.clone()
        for group_strength, patches in strength_groups.items():
            new_model.add_patches(patches, strength_patch=group_strength)

        return (new_model,)