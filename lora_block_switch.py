import folder_paths

import comfy.utils
import comfy.lora
import comfy.lora_convert

from enum import Enum

import torch
import os

class LoRA_Block_Switch:
    def __init__(self):
        self.loaded_lora = None

    @classmethod
    def INPUT_TYPES(s):
        lora_names = folder_paths.get_filename_list("loras")
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "lora_name": (lora_names, ),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                "strength_clip": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                "block_vector": ("STRING", {
                    "multiline": True, 
                    "placeholder": "block weight vectors", 
                    "default": "1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1", 
                    "pysssss.autocomplete": False}),
            },
            "optional": {
                "debug_output": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP",)
    RETURN_NAMES = ("model", "clip",)
    FUNCTION = "load"

    CATEGORY = "advanced/loaders/Trolljump"

    @staticmethod
    def fullprefix_layerdictname(k, prefix, offset):       
        k_part = k[len(prefix):]
        k_split = k_part.split('.')
        k_num = int(k_split[offset])

        full_prefix = prefix + ".".join(k_split[: offset]) + "."
        layer_dict_name = full_prefix + str(k_num)

        return full_prefix, layer_dict_name

    @staticmethod
    def apply_patches(key, weights, model, ratio, strength_model):

        if ratio == 0 or ratio is None:
            return

        if (not model is None) and (not weights is None) and (strength_model != 0):
            model.add_patches({key: weights}, strength_model * ratio)

    @staticmethod
    def reset_layerscount(layers):
        for layer_dict_name, layer_data in layers.items():
            layers[layer_dict_name] = (layer_data[0], 0,)

    @staticmethod
    def add_patches(key, prefix, offset, layers, ratios = None, model = None, weights = None, strength_model = 0, debugOutput = False):

        if isinstance(key, tuple):
            k = key[0]
        else:
            k = key

        if not k.endswith(".weight"):
            return True

        if not k.startswith(prefix):
            return False
        
        try: 
            full_prefix, layer_dict_name = LoRA_Block_Switch.fullprefix_layerdictname(k, prefix, offset)
        except Exception as e:
            return True

        if not layer_dict_name in layers:
            layers[layer_dict_name] = (full_prefix, 1,)
        else:
            elements_count = layers[layer_dict_name][1]
            layers[layer_dict_name] = (full_prefix, elements_count + 1)

        k_num = list(layers.keys()).index(layer_dict_name)

        if (debugOutput):
            print(f"{k_num} {prefix} {k}")

        if (ratios is None) or (k_num >= len(ratios)):
            return True
                
        ratio = float(ratios[k_num])
    
        LoRA_Block_Switch.apply_patches(key, weights, model, ratio, strength_model)

        return True

    @staticmethod
    def prepare_ratios(block_vector):
        block_vector_no_comments = "\n".join(line.split('#')[0].rstrip() for line in block_vector.splitlines())
        ratios = [s.strip() for s in block_vector_no_comments.split(',')]
        return ratios

    @staticmethod
    def iterate_types(key, layers, ratios = None, model_lora = None, clip_lora = None, weights = None, strength_model = 0, strength_clip = 0, debugOutput = False):
        if LoRA_Block_Switch.add_patches(key, "diffusion_model.", 1, layers, ratios, model_lora, weights, strength_model, debugOutput): return
        if LoRA_Block_Switch.add_patches(key, "text_encoders.", 0, layers, ratios, clip_lora, weights, strength_clip, debugOutput): return
        if LoRA_Block_Switch.add_patches(key, "clip_l.transformer.text_model.encoder.", 1, layers, ratios, clip_lora, weights, strength_clip, debugOutput): return
        if LoRA_Block_Switch.add_patches(key, "clip_g.transformer.text_model.encoder.", 1, layers, ratios, clip_lora, weights, strength_clip, debugOutput): return
        if LoRA_Block_Switch.add_patches(key, "clip_h.transformer.text_model.encoder.", 1, layers, ratios, clip_lora, weights, strength_clip, debugOutput): return

        return
    
    @staticmethod
    def prepare_keymap(model, clip):
        key_map = {}
        if model is not None:
            key_map = comfy.lora.model_lora_keys_unet(model.model, key_map)
        if clip is not None:
            key_map = comfy.lora.model_lora_keys_clip(clip.cond_stage_model, key_map)

        return key_map
    
    @staticmethod
    def keymap_layers(model, clip, debugOutput = False):
        key_map = LoRA_Block_Switch.prepare_keymap(model, clip)

        layers = {}
        for _, key in key_map.items():
            try: 
                LoRA_Block_Switch.iterate_types(key, layers, debugOutput=debugOutput)

            except Exception as e:
                print(f"{key} Error occurred while applying block weights: {e}")

        layers = dict(sorted(layers.items(), key=lambda layer_data: layer_data[1][0]))

        return key_map, layers

    def apply_lora(model, clip, lora, strength_model, strength_clip, block_vector, debugOutput = False):

        model_lora = model.clone()
        clip_lora = clip.clone()

        ratios = LoRA_Block_Switch.prepare_ratios(block_vector)
        key_map, layers = LoRA_Block_Switch.keymap_layers(model_lora, clip_lora, debugOutput)
        loaded = comfy.lora.load_lora(
            comfy.lora_convert.convert_lora(lora), 
            key_map
        )

        for key, weights in loaded.items():
            try: 
                LoRA_Block_Switch.iterate_types(key, layers, ratios, model_lora, clip_lora, weights, strength_model, strength_clip, debugOutput)

            except Exception as e:
                print(f"{key} Error occurred while applying block weights: {e}")

        return model_lora, clip_lora

    def load(self, model, clip, lora_name, strength_model, strength_clip, block_vector, debug_output):
        if strength_model == 0 and strength_clip == 0:
            return model, clip
        
        lora_path = folder_paths.get_full_path("loras", lora_name)
        lora = None
        if self.loaded_lora is not None:
            if self.loaded_lora[0] == lora_path:
                lora = self.loaded_lora[1]
            else:
                temp = self.loaded_lora
                self.loaded_lora = None
                del temp

        if lora is None:
            lora = comfy.utils.load_torch_file(lora_path, safe_load=True)
            self.loaded_lora = (lora_path, lora)

        model_lora, clip_lora = LoRA_Block_Switch.apply_lora(model, clip, lora, strength_model, strength_clip, block_vector, debug_output)
        return (model_lora, clip_lora,)

class Fill_Presets(Enum):
    All_1 = "All 1"
    All_0 = "All 0"

class Model_Block_Info:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
            },
            "optional": {
                "preset": ([preset.value for preset in Fill_Presets], {"default": Fill_Presets.All_1.value}),
                "debug_output": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("info",)
    FUNCTION = "get_info"

    CATEGORY = "advanced/loaders/Trolljump"

    def get_info(self, model, clip, preset, debug_output):

        _, layers = LoRA_Block_Switch.keymap_layers(model, clip, debug_output)

        prefixes = {}
        for layer_dict_name, layer_data in layers.items():
            prefix = layer_data[0]
            if prefix in prefixes:
                prefixes[prefix] += 1
            else:
                prefixes[prefix] = 0

        fill_value = "0"
        if preset == Fill_Presets.All_1.value:
            fill_value = "1"

        text = ""
        prev_prefix = None
        layer_number = 0
        prefix_count = 0
        for layer_dict_name, layer_data in layers.items():
            prefix = layer_data[0]
            elements_count = layer_data[1]

            if (not prev_prefix is None) and prev_prefix != prefix:
                if not debug_output:
                    text += f"# {prev_prefix}\n"
                text += (f"{fill_value}," * prefix_count) + "\n\n"
                prefix_count = 0
    
            if debug_output:
                text += f"# {layer_number}: {layer_dict_name} [{elements_count}]\n"

            layer_number += 1

            prev_prefix = prefix
            prefix_count += 1

        if prefix_count > 0:
            if not debug_output:
                text += f"# {prev_prefix}\n"
            text += (f"{fill_value}," * prefix_count) + "\n\n"

        if debug_output:
            print(f"layers count: {len(layers)}")
            print(f"{text}")

        return (text,)

class Model_Keymap_Info:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
            },
            "optional": {
                "filter": ("STRING", {"default": ""}),
                "debug_output": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("info",)
    FUNCTION = "get_info"

    CATEGORY = "advanced/loaders/Trolljump"

    def get_info(self, model, clip, filter, debug_output):

        key_map = LoRA_Block_Switch.prepare_keymap(model, clip)

        text = ""
        for key_src, key_dst in key_map.items():
            if len(filter) == 0 or filter in key_src or filter in key_dst:
                text += f"{key_src} == {key_dst}\n"

        if debug_output:
            print(f"keymap info:")
            print(f"{text}")

        return (text,)