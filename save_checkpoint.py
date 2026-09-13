import os
import json
import struct
import folder_paths
import torch
import safetensors.torch
import comfy.utils
import comfy.model_patcher
import comfy.lora

def get_unique_path(base_dir: str, model_name: str, ext: str = ".safetensors") -> str:
    full_path = os.path.join(base_dir, f"{model_name}{ext}")
    if not os.path.exists(full_path):
        return full_path
    counter = 1
    while True:
        new_path = os.path.join(base_dir, f"{model_name}_{counter}{ext}")
        if not os.path.exists(new_path):
            return new_path
        counter += 1

def patch_safetensors_header(file_path: str, formats_map: dict):
    if not formats_map:
        return
    with open(file_path, "r+b") as f:
        header_size_bytes = f.read(8)
        header_size = struct.unpack('<Q', header_size_bytes)[0]
        header_json_bytes = f.read(header_size)
        header_dict = json.loads(header_json_bytes.decode('utf-8'))
        modified = False
        
        for k, fmt in formats_map.items():
            if k in header_dict:
                header_dict[k]["format"] = fmt
                modified = True
                
        if "__metadata__" in header_dict and "__padding__" in header_dict["__metadata__"]:
            del header_dict["__metadata__"]["__padding__"]
            if not header_dict["__metadata__"]:
                del header_dict["__metadata__"]

        if modified:
            new_header_str = json.dumps(header_dict, separators=(',', ':'))
            new_header_bytes = new_header_str.encode('utf-8')
            if len(new_header_bytes) > header_size:
                raise RuntimeError(f"[Trolljump] Patched header ({len(new_header_bytes)} bytes) is larger than original ({header_size} bytes). Padding was insufficient!")
            padded_header_bytes = new_header_bytes.ljust(header_size, b' ')
            f.seek(8)
            f.write(padded_header_bytes)

def bake_patches_into_sd(patcher_wrapper, raw_sd, skip_keys=None):
    if skip_keys is None:
        skip_keys = set()
        
    patcher = patcher_wrapper
    if hasattr(patcher_wrapper, "get_key_patches"):
        patcher = patcher_wrapper
    elif hasattr(patcher_wrapper, "patcher"):
        patcher = patcher_wrapper.patcher
        
    if patcher is None or not hasattr(patcher, "patches") or not patcher.patches:
        return raw_sd
        
    baked_sd = {}
    baked_success = 0
    baked_failed = 0
    skipped = 0
    
    active_patches = patcher.patches
    calc_func = getattr(comfy.lora, "calculate_weight", None)
    if calc_func is None:
        calc_func = patcher.calculate_weight
    
    for k, v in raw_sd.items():
        # Prevent attempting to bake into quantized/packed tensors
        if k in skip_keys:
            baked_sd[k] = v
            skipped += 1
            continue
            
        patches = active_patches.get(k)
        if not patches and not k.endswith(".weight") and not k.endswith(".bias"):
            patches = active_patches.get(k + ".weight")
            
        if patches:
            try:
                orig_dtype = v.dtype
                v_clone = v.clone()
                dummy_key = k
                if not k.endswith(".weight") and not k.endswith(".bias"):
                    dummy_key = k + ".weight"
                    
                v_baked = calc_func(patches, v_clone, dummy_key)
                
                if v_baked.dtype != orig_dtype:
                    v_baked = v_baked.to(orig_dtype)
                    
                baked_sd[k] = v_baked
                baked_success += 1
            except Exception as calc_err:
                # Catch any residual shape mismatches silently
                baked_sd[k] = v
                baked_failed += 1
        else:
            baked_sd[k] = v
            skipped += 1
            
    if baked_success > 0 or baked_failed > 0:
        print(f"\n[Trolljump] Bake Summary: {baked_success} baked | {baked_failed} failed | {skipped} skipped (quantized or unpatched).\n")
        
    return baked_sd

class Save_Checkpoint:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "save_mode": (
                    ["Checkpoint", "Diffusion only", "CLIP only", "VAE only"], 
                    {"default": "Checkpoint"}
                ),
                "save_path": ("STRING", {"default": "checkpoints"}),
                "model_name": ("STRING", {"default": "trolljump_model"}),
            },
            "optional": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save_checkpoint"
    OUTPUT_NODE = True 
    CATEGORY = "advanced/savers/Trolljump"

    def save_checkpoint(self, save_mode, save_path, model_name, model=None, clip=None, vae=None):
        if os.path.isabs(save_path):
            base_dir = save_path
        else:
            base_dir = os.path.join(folder_paths.models_dir, save_path)
        
        os.makedirs(base_dir, exist_ok=True)
        output_path = get_unique_path(base_dir, model_name, ".safetensors")

        sd = {}
        formats_for_header = {}
        
        orig_lazy = comfy.model_patcher.LazyCastingParamPiece

        def safe_lazy_cast(caster, group_key, tensor):
            if not getattr(tensor, "is_floating_point", lambda: False)() and not getattr(tensor, "is_complex", lambda: False)():
                if tensor.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
                    return tensor
            return orig_lazy(caster, group_key, tensor)

        comfy.model_patcher.LazyCastingParamPiece = safe_lazy_cast

        try:
            if save_mode in ["Checkpoint", "Diffusion only"]:
                if model is None:
                    raise ValueError(f"[Trolljump] 'model' is required for {save_mode} mode.")
                
                raw_quant_paths = {}
                quant_keys_to_skip = set()
                
                if hasattr(model, "model") and hasattr(model.model, "named_modules"):
                    for name, mod in model.model.named_modules():
                        mod_class = str(type(mod)).lower()
                        # Detect any quantized layers to skip baking and preserve metadata
                        if any(q in mod_class for q in ['nvfp4', 'w4a8', 'w4a4', 'mxfp8', 'fp8']):
                            quant_keys_to_skip.add(name + ".weight")
                            if 'nvfp4' in mod_class:
                                raw_quant_paths[name] = 'nvfp4'
                            elif 'w4a8' in mod_class:
                                raw_quant_paths[name] = 'asym_w4a8_int8'
                            elif 'w4a4' in mod_class:
                                raw_quant_paths[name] = 'convrot_w4a4'

                raw_unet = model.model.state_dict()
                # Pass the isolated keys to the baker so it doesn't crash on packed bytes
                raw_unet = bake_patches_into_sd(model, raw_unet, skip_keys=quant_keys_to_skip)
                
                for k, v in raw_unet.items():
                    final_k = k
                    if save_mode == "Checkpoint":
                        if final_k.startswith("diffusion_model."):
                            final_k = "model." + final_k
                        elif not final_k.startswith("model."):
                            final_k = "model.diffusion_model." + final_k
                    elif save_mode == "Diffusion only":
                        if final_k.startswith("model.diffusion_model."):
                            final_k = final_k.replace("model.diffusion_model.", "", 1)
                        elif final_k.startswith("diffusion_model."):
                            final_k = final_k.replace("diffusion_model.", "", 1)
                            
                    for q_name, q_fmt in raw_quant_paths.items():
                        if k == q_name + ".weight":
                            formats_for_header[final_k] = q_fmt
                            break
                            
                    sd[final_k] = v

            if save_mode in ["Checkpoint", "CLIP only"] and clip is not None:
                raw_clip = clip.get_sd()
                raw_clip = bake_patches_into_sd(clip, raw_clip)
                for k, v in raw_clip.items():
                    final_k = k
                    if save_mode == "Checkpoint":
                        if final_k.startswith("cond_stage_model."):
                            final_k = final_k.replace("cond_stage_model.", "text_encoders.", 1)
                        elif not final_k.startswith("text_encoders."):
                            final_k = "text_encoders." + final_k
                    sd[final_k] = v
                    
            if save_mode in ["Checkpoint", "VAE only"] and vae is not None:
                raw_vae = vae.get_sd()
                raw_vae = bake_patches_into_sd(vae, raw_vae)
                for k, v in raw_vae.items():
                    final_k = k
                    if save_mode == "Checkpoint":
                        if final_k.startswith("first_stage_model."):
                            final_k = final_k.replace("first_stage_model.", "vae.", 1)
                        elif not final_k.startswith("vae."):
                            final_k = "vae." + final_k
                    sd[final_k] = v

        finally:
            comfy.model_patcher.LazyCastingParamPiece = orig_lazy

        e8m0_type = getattr(torch, "float8_e8m0fnu", None)
        e4m3_type = getattr(torch, "float8_e4m3fn", None)
        e8m0_keys = []
        
        for k, v in list(sd.items()):
            if e8m0_type is not None and getattr(v, "dtype", None) == e8m0_type:
                e8m0_keys.append(k)
                if e4m3_type is not None:
                    sd[k] = v.view(e4m3_type)
                else:
                    sd[k] = v.view(torch.int8)

        if e8m0_keys:
            for scale_key in e8m0_keys:
                base_name = scale_key.rsplit('.', 1)[0]
                weight_key = base_name + ".weight"
                if weight_key in sd:
                    formats_for_header[weight_key] = "mxfp8"

        if formats_for_header or e8m0_keys:
            print(f"\n[Trolljump] Detected {len(formats_for_header)} quantized blocks and {len(e8m0_keys)} exotic scales.")
            print("[Trolljump] Padding header for custom format restoration...")
            metadata = {"__padding__": " " * 8192}
            safetensors.torch.save_file(sd, output_path, metadata=metadata)
            patch_safetensors_header(output_path, formats_for_header)
        else:
            comfy.utils.save_torch_file(sd, output_path)
            
        print(f"\n[Trolljump] Successfully saved {save_mode} to: {output_path}\n")

        return {}
