import gc
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

import comfy.lora
import comfy.model_management as mm
import comfy.ops

try:
    import comfy.lora_convert as comfy_lora_convert
except Exception:
    comfy_lora_convert = None

from .model_arch_detector import (
    ARCH_FLUX1_DEV,
    ARCH_KREA2,
    ARCH_MINIMAX_H3,
    ARCH_QWEN_IMAGE,
    ARCH_QWEN_IMAGE_21,
    ARCH_SD15,
    ARCH_SDXL,
    ARCH_UNKNOWN,
    MODEL_TYPE_CHOICES,
    ModelArchInfo,
    collect_linear_layers,
    detect_model_architecture,
    unwrap_model,
)


# =============================================================================
# Default Prompts & Pure Length/Phrasing Debiasing Pairs
# =============================================================================

DEFAULT_CONTRASTIVE_PAIRS = """# Format: negative_pole || positive_pole (one pair per line)
Close-up portrait of a young woman in a linen shirt in a studio, even diffused overcast lighting, soft gentle illumination, low tonal contrast || Close-up portrait of a young woman in a linen shirt in a studio, harsh directional spotlight lighting, deep crisp chiaroscuro shadows, high tonal contrast
Medium shot of an elderly carpenter in a wooden workshop, flat ambient daylight, smooth uniform fill light, subtle gentle shading || Medium shot of an elderly carpenter in a wooden workshop, strong narrow side light, heavy dramatic shadow falloff, stark crisp shading
Minimalist living room with a leather sofa and potted plant, uniform soft window light, bright airy even atmosphere, balanced gentle exposure || Minimalist living room with a leather sofa and potted plant, sharp diagonal sunbeam light, dark moody shadowed corners, intense highlight contrast
Narrow European cobblestone street with brick cafes and bicycles, overcast hazy sky lighting, soft flat illumination, even smooth midtones || Narrow European cobblestone street with brick cafes and bicycles, low angled sun lighting, long crisp dark shadows, blazing bright highlights
Ceramic vase with white lilies and pears on a wooden table, large softbox studio lighting, smooth delicate shading, muted low contrast || Ceramic vase with white lilies and pears on a wooden table, single narrow beam lighting, razor-sharp black shadows, bold chiaroscuro contrast
Brutalist concrete museum facade with geometric balconies, uniform cloudy daylight, flat even surface tones, gentle soft depth || Brutalist concrete museum facade with geometric balconies, fierce direct sunlight, stark geometric black shadows, extreme sculptural contrast
Full-body photograph of a grey wolf standing on mossy rocks, diffused misty forest light, soft even fur illumination, subtle flat shading || Full-body photograph of a grey wolf standing on mossy rocks, piercing backlit rim light, deep dark shadow silhouettes, dramatic lighting contrast
Vintage silver sports car parked on an empty asphalt lot, overcast diffused sky light, smooth soft body reflections, gentle low contrast || Vintage silver sports car parked on an empty asphalt lot, harsh overhead beam light, sharp specular glare highlights, deep pitch-black shadows
Wide view of rocky mountain cliffs overlooking a calm lake, flat uniform grey daylight, soft even atmospheric light, muted low contrast || Wide view of rocky mountain cliffs overlooking a calm lake, dramatic storm-break sunrays, deep brooding cliff shadows, intense light contrast
Weathered iron helmet resting on a stone pedestal, soft wrap-around studio light, even matte metallic sheen, smooth shadow transitions || Weathered iron helmet resting on a stone pedestal, hard pinpoint spotlight, brilliant metallic glint highlights, abrupt dark shadow edges"""

DEFAULT_DEBIAS_PAIRS = """# Optional semantic guards to project out (format: pole_a || pole_b)
# Example: A sunlit city park at noon, bright midday || A dark city park at midnight, deep night
# Example: A vibrant full-color photograph of a flower market || A monochrome black and white photograph of a flower market"""

AUTO_PHRASING_DEBIAS_PAIRS: List[Tuple[str, str]] = [
    (
        "A wooden chair beside a window",
        "A simple chair constructed from wood standing right next to a clear glass window",
    ),
    (
        "A red apple on a plate",
        "A single fresh red apple resting calmly on top of a plain ceramic plate",
    ),
    (
        "A stone bridge over a river",
        "An old bridge made of natural stone crossing gently above a flowing river",
    ),
    (
        "A small boat near the shore",
        "A compact wooden boat floating quietly close to the sandy shoreline",
    ),
    (
        "A leather backpack on a bench",
        "An ordinary brown leather backpack sitting neatly upon a wooden park bench",
    ),
    (
        "A glass cup next to a book",
        "A clear drinking glass positioned right beside a closed hardcover book on the desk",
    ),
    (
        "A bicycle parked by a wall",
        "A classic metal bicycle leaning steadily against the side of a brick building wall",
    ),
    (
        "A ceramic mug on a shelf",
        "A plain everyday ceramic mug placed carefully on a narrow wooden kitchen shelf",
    ),
]


class _EarlyCaptureExit(Exception):
    """Internal sentinel used to abort model forward right after capturing text-pathway activations."""


# =============================================================================
# Parsing & Quantization-Safe Weight Dequantization
# =============================================================================

def _parse_prompt_pairs(text: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    if not text:
        return pairs
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "||" not in line:
            continue
        left, right = line.split("||", 1)
        left, right = left.strip(), right.strip()
        if left and right:
            pairs.append((left, right))
    return pairs


def _dequantize_linear_weight(
    mod: nn.Module,
    target_device: torch.device,
    target_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Dequantizes frozen Linear weights (standard, FP8 scaled, NVFP4, MXFP8, GGUF, bnb 4-bit) cleanly."""
    weight = getattr(mod, "weight", None)
    bias = getattr(mod, "bias", None)
    w_dense: Optional[torch.Tensor] = None

    if hasattr(mod, "dequantize") and callable(mod.dequantize):
        try:
            tmp = mod.dequantize()
            if isinstance(tmp, torch.Tensor):
                w_dense = tmp.detach().to(device=target_device, dtype=target_dtype)
        except Exception:
            pass

    if w_dense is None and weight is not None and hasattr(weight, "dequantize") and callable(weight.dequantize):
        try:
            tmp = weight.dequantize()
            if isinstance(tmp, torch.Tensor):
                w_dense = tmp.detach().to(device=target_device, dtype=target_dtype)
        except Exception:
            pass

    if w_dense is None and weight is not None and hasattr(mod, "get_weight") and callable(mod.get_weight):
        try:
            tmp = mod.get_weight(weight, target_dtype)
            if isinstance(tmp, torch.Tensor):
                w_dense = tmp.detach().to(device=target_device, dtype=target_dtype)
        except Exception:
            pass

    if w_dense is None and weight is not None and getattr(weight, "quant_state", None) is not None:
        try:
            import bitsandbytes as bnb
            tmp = bnb.functional.dequantize_4bit(weight.data, weight.quant_state)
            w_dense = tmp.detach().to(device=target_device, dtype=target_dtype)
        except Exception:
            pass

    if w_dense is None and getattr(mod, "comfy_cast_weights", False):
        try:
            dummy = torch.zeros((1, 1), device=target_device, dtype=target_dtype)
            w_cast, b_cast = comfy.ops.cast_bias_weight(mod, dummy)
            if hasattr(w_cast, "dequantize") and callable(w_cast.dequantize):
                w_cast = w_cast.dequantize()
            if isinstance(w_cast, torch.Tensor) and w_cast.is_floating_point():
                w_dense = w_cast.detach().to(device=target_device, dtype=target_dtype)
                b_dense = (
                    b_cast.detach().to(device=target_device, dtype=target_dtype)
                    if isinstance(b_cast, torch.Tensor)
                    else None
                )
                return w_dense, b_dense
        except Exception:
            pass

    if w_dense is None:
        if weight is None or not isinstance(weight, torch.Tensor):
            raise RuntimeError(f"Cannot extract dense weight from {type(mod).__name__}")
        w_dense = weight.detach().to(device=target_device, dtype=target_dtype)
        scale = getattr(mod, "weight_scale", None)
        if scale is None:
            scale = getattr(mod, "scale_weight", None)
        if isinstance(scale, torch.Tensor):
            s = scale.detach().to(device=target_device, dtype=target_dtype)
            if s.ndim == 1 and s.shape[0] == w_dense.shape[0]:
                s = s.view(-1, 1)
            w_dense = w_dense * s

    b_dense = None
    if isinstance(bias, torch.Tensor):
        if hasattr(bias, "dequantize") and callable(bias.dequantize):
            b_dense = bias.dequantize().detach().to(device=target_device, dtype=target_dtype)
        else:
            b_dense = bias.detach().to(device=target_device, dtype=target_dtype)

    return w_dense, b_dense


# =============================================================================
# ComfyUI Native LoRA Binding Verification
# =============================================================================

def _verify_comfy_lora_binding(
    model_patcher: Any,
    lora_dict: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    """Tests whether ComfyUI's native load_lora + ModelPatcher.add_patches actually bind lora_dict."""
    info: Dict[str, Any] = {
        "input_tensors": len(lora_dict),
        "matched_patches": 0,
        "accepted_by_patcher": 0,
        "accepted_keys": [],
        "rejected_keys": [],
        "error": "",
    }
    if model_patcher is None or not hasattr(model_patcher, "model"):
        info["error"] = "ModelPatcher unavailable for verification"
        return info

    try:
        key_map = comfy.lora.model_lora_keys_unet(model_patcher.model, {})
        work_lora = lora_dict
        if comfy_lora_convert is not None and hasattr(comfy_lora_convert, "convert_lora"):
            work_lora = comfy_lora_convert.convert_lora(lora_dict)

        try:
            loaded = comfy.lora.load_lora(work_lora, key_map, log_missing=False)
        except TypeError:
            loaded = comfy.lora.load_lora(work_lora, key_map)

        info["matched_patches"] = len(loaded)
        probe_clone = model_patcher.clone()
        accepted = probe_clone.add_patches(loaded, strength_patch=1.0)
        accepted_set = set(accepted) if accepted is not None else set()

        info["accepted_by_patcher"] = len(accepted_set)
        info["accepted_keys"] = [str(k) for k in list(accepted_set)[:6]]
        info["rejected_keys"] = [str(k) for k in loaded.keys() if k not in accepted_set][:6]
    except Exception as e:
        info["error"] = str(e)

    return info


def _find_working_key_prefix(
    model_patcher: Any,
    target_path: str,
    probe_tensor: torch.Tensor,
    is_diff_b: bool,
) -> Optional[str]:
    """Finds the exact key prefix accepted by comfy.lora.model_lora_keys_unet for target_path."""
    candidates = [
        f"diffusion_model.{target_path}",
        f"lora_unet_{target_path.replace('.', '_')}",
        target_path,
    ]
    try:
        key_map = comfy.lora.model_lora_keys_unet(model_patcher.model, {})
        expected_w = f"diffusion_model.{target_path}.weight"
        for k_alias, dest in key_map.items():
            dest_name = dest[0] if isinstance(dest, tuple) else dest
            if dest_name == expected_w and k_alias not in candidates:
                candidates.append(k_alias)
    except Exception:
        pass

    for prefix in candidates:
        if is_diff_b:
            test_dict = {f"{prefix}.diff_b": probe_tensor}
        else:
            test_dict = {
                f"{prefix}.lora_down.weight": torch.zeros((1, 1), dtype=torch.float32),
                f"{prefix}.lora_up.weight": torch.zeros((1, 1), dtype=torch.float32),
                f"{prefix}.alpha": torch.tensor(1.0, dtype=torch.float32),
            }
        res = _verify_comfy_lora_binding(model_patcher, test_dict)
        if res["accepted_by_patcher"] > 0:
            return prefix

    return None


# =============================================================================
# CLIP Encoding & Active Token Mask Extraction
# =============================================================================

def _extract_token_ids_from_comfy_tokens(tokens_dict: Any) -> Optional[List[int]]:
    if not isinstance(tokens_dict, dict) or not tokens_dict:
        return None
    chosen_key = next(iter(tokens_dict.keys()))
    for pref in ("t5xxl", "qwen", "umt5", "t5", "mistral", "l", "g"):
        for k in tokens_dict.keys():
            if pref in k.lower():
                chosen_key = k
                break
        else:
            continue
        break

    chunks = tokens_dict.get(chosen_key)
    if not isinstance(chunks, list) or not chunks:
        return None

    ids: List[int] = []
    for chunk in chunks:
        if isinstance(chunk, list):
            for item in chunk:
                if isinstance(item, (tuple, list)) and len(item) >= 1:
                    ids.append(int(item[0]))
                elif isinstance(item, int):
                    ids.append(item)
    return ids if ids else None


def _build_active_token_mask(
    seq_len: int,
    cond_meta: Dict[str, Any],
    tokens_dict: Any,
    is_clip77: bool = False,
) -> torch.Tensor:
    """Returns a 1D boolean mask [seq_len] marking active (non-padding) tokens."""
    attn_mask = cond_meta.get("attention_mask") if isinstance(cond_meta, dict) else None
    if isinstance(attn_mask, torch.Tensor):
        m = attn_mask.detach().to(device="cpu")
        if m.ndim >= 2:
            m = m[0]
        m = m.reshape(-1)
        if m.shape[0] == seq_len:
            bmask = m > 0
            if bmask.any():
                return bmask

    token_ids = _extract_token_ids_from_comfy_tokens(tokens_dict)
    if token_ids is not None and len(token_ids) == seq_len:
        mask = torch.ones((seq_len,), dtype=torch.bool)
        if is_clip77 and seq_len % 77 == 0:
            for start in range(0, seq_len, 77):
                chunk = token_ids[start : start + 77]
                mask[start] = False  # BOS
                eot_seen = False
                for offset in range(1, 77):
                    tid = chunk[offset]
                    if tid in (0, 49407):
                        if not eot_seen and tid == 49407:
                            eot_seen = True
                            mask[start + offset] = True
                        else:
                            mask[start + offset] = False
        else:
            pad_candidates = {0, 1, 2, 151643, 151645, 49407}
            if seq_len >= 2 and token_ids[-1] in pad_candidates:
                pad_id = token_ids[-1]
                idx = seq_len - 1
                while idx > 0 and token_ids[idx] == pad_id:
                    mask[idx] = False
                    idx -= 1
            if seq_len >= 2 and token_ids[0] in pad_candidates and token_ids[1] == token_ids[0]:
                pad_id = token_ids[0]
                idx = 0
                while idx < seq_len - 1 and token_ids[idx] == pad_id:
                    mask[idx] = False
                    idx += 1

        if mask.any():
            return mask

    return torch.ones((seq_len,), dtype=torch.bool)


def _encode_prompt_cached(clip: Any, prompt: str, is_clip77: bool = False) -> Dict[str, Any]:
    """Encodes a single text prompt on ComfyUI CLIP and returns CPU tensors + active mask."""
    tokens = clip.tokenize(prompt)
    if hasattr(clip, "encode_from_tokens_scheduled"):
        cond_list = clip.encode_from_tokens_scheduled(tokens)
        cond_tensor = cond_list[0][0]
        cond_meta = cond_list[0][1] if len(cond_list[0]) > 1 and isinstance(cond_list[0][1], dict) else {}
    else:
        out = clip.encode_from_tokens(tokens, return_pooled=True, return_dict=True)
        cond_tensor = out["cond"]
        cond_meta = {k: v for k, v in out.items() if k != "cond"}

    c_cpu = cond_tensor.detach().to(device="cpu", dtype=torch.float32).clone()
    if c_cpu.ndim == 2:
        c_cpu = c_cpu.unsqueeze(0)

    seq_len = int(c_cpu.shape[1])
    active_mask = _build_active_token_mask(seq_len, cond_meta, tokens, is_clip77=is_clip77)

    meta_cpu: Dict[str, Any] = {}
    for k, v in cond_meta.items():
        if isinstance(v, torch.Tensor):
            meta_cpu[k] = v.detach().to(device="cpu").clone()
        elif isinstance(v, (int, float, str, bool)):
            meta_cpu[k] = v

    pooled_cpu: Optional[torch.Tensor] = None
    if "pooled_output" in meta_cpu and isinstance(meta_cpu["pooled_output"], torch.Tensor):
        pooled_cpu = meta_cpu["pooled_output"].to(dtype=torch.float32)

    return {
        "cond": c_cpu,
        "meta": meta_cpu,
        "mask": active_mask,
        "pooled": pooled_cpu,
    }


# =============================================================================
# Target Layer Selection, VRAM Cache Eviction & Activation Extraction
# =============================================================================

def _select_dit_injection_target(
    dm: nn.Module,
    arch_info: ModelArchInfo,
) -> Tuple[List[str], str, nn.Module]:
    """Returns (pathway_child_names, target_linear_path, target_linear_module) for DiT models."""
    pathway_names = list(arch_info.text_pathway_names)
    if arch_info.arch_id == ARCH_MINIMAX_H3 and hasattr(dm, "condition_proj") and "condition_proj" not in pathway_names:
        pathway_names.insert(0, "condition_proj")

    if not pathway_names:
        raise RuntimeError(
            f"Could not locate text entry pathway in {type(dm).__name__} for architecture '{arch_info.display_name}'."
        )

    candidates: List[Tuple[str, nn.Module]] = []
    for child_name in pathway_names:
        child_mod = getattr(dm, child_name, None)
        if child_mod is None:
            continue
        for rel_path, lin_mod in collect_linear_layers(child_mod, prefix=child_name):
            low = rel_path.lower()
            if any(bad in low for bad in ("adaln", "mod", "time_embed", "audio", "text_norm", "txt_norm")):
                continue
            candidates.append((rel_path, lin_mod))

    if not candidates:
        raise RuntimeError(
            f"No eligible Linear layers found inside text pathway {pathway_names} of {type(dm).__name__}."
        )

    if arch_info.arch_id == ARCH_KREA2:
        mlp_cands = [c for c in candidates if "mlp" in c[0].lower()]
        if mlp_cands:
            target_path, target_mod = mlp_cands[-1]
            return pathway_names, target_path, target_mod

    if arch_info.arch_id == ARCH_QWEN_IMAGE_21:
        # Prefer txt_in.out_layer (comfy ops Linear; avoids Dynamic VRAM bug on txt_in.text_norm)
        out_cands = [c for c in candidates if "out_layer" in c[0].lower()]
        if out_cands:
            target_path, target_mod = out_cands[-1]
            return pathway_names, target_path, target_mod

    if arch_info.arch_id == ARCH_MINIMAX_H3:
        proj_cands = [c for c in candidates if "refiner" not in c[0].lower()]
        if proj_cands:
            bias_cands = [c for c in proj_cands if getattr(c[1], "bias", None) is not None]
            target_path, target_mod = (bias_cands[-1] if bias_cands else proj_cands[-1])
            return pathway_names, target_path, target_mod
        # Fallback if a custom H3 build lacks condition_proj: prefer dense attn.out_proj over sparse SwiGLU fc2
        out_proj_cands = [c for c in candidates if "out_proj" in c[0].lower()]
        pool = out_proj_cands if out_proj_cands else candidates
        target_path, target_mod = pool[-1]
        return pathway_names, target_path, target_mod

    # Default: final projection layer (Z Image -> cap_embedder.1, Wan -> text_embedding.2,
    # Flux.1/2 -> txt_in, Qwen Image v1 -> txt_in)
    target_path, target_mod = candidates[-1]
    return pathway_names, target_path, target_mod


def _evict_model_from_vram(model_patcher: Any, base_model: Any, log_fn=None) -> int:
    """
    Cleanly unpatches and evicts any resident LoadedModel wrapping base_model from
    comfy.model_management.current_loaded_models while keeping CLIP/VAE cached in VRAM.
    Forces the next KSampler run to perform a fresh patch_model() with the updated slider.
    """
    if base_model is None:
        return 0

    evicted = 0
    loaded_list = getattr(mm, "current_loaded_models", None)
    if loaded_list:
        for i in range(len(loaded_list) - 1, -1, -1):
            lm = loaded_list[i]
            try:
                lm_patcher = getattr(lm, "model", None)
                lm_base = getattr(lm_patcher, "model", None)
                if lm_base is base_model:
                    try:
                        lm.model_unload(unpatch_weights=True)
                    except TypeError:
                        lm.model_unload()
                    loaded_list.pop(i)
                    evicted += 1
            except Exception as e:
                if log_fn:
                    log_fn(f"Notice: model_unload warning ({e})")

    if model_patcher is not None and hasattr(model_patcher, "unpatch_model"):
        try:
            offload_dev = getattr(model_patcher, "offload_device", torch.device("cpu"))
            if getattr(model_patcher, "backup", None) or getattr(base_model, "model_loaded_weight_memory", 0) > 0:
                try:
                    model_patcher.unpatch_model(device_to=offload_dev, unpatch_weights=True)
                except TypeError:
                    model_patcher.unpatch_model(offload_dev)
        except Exception:
            pass

    if evicted > 0:
        mm.soft_empty_cache()
        if log_fn:
            log_fn(f"Evicted {evicted} resident model instance(s) from VRAM for clean repatching.")

    return evicted


def _move_cond_tree(val: Any, device: torch.device, dtype: torch.dtype) -> Any:
    if isinstance(val, torch.Tensor):
        if val.is_floating_point():
            return val.to(device=device, dtype=dtype)
        return val.to(device=device)
    if isinstance(val, list):
        return [_move_cond_tree(x, device, dtype) for x in val]
    if isinstance(val, tuple):
        return tuple(_move_cond_tree(x, device, dtype) for x in val)
    if isinstance(val, dict):
        return {k: _move_cond_tree(v, device, dtype) for k, v in val.items()}
    return val


def _extract_pathway_activations(
    model_patcher: Any,
    base_model: Any,
    dm: nn.Module,
    arch_info: ModelArchInfo,
    pathway_names: List[str],
    target_path: str,
    target_mod: nn.Module,
    encoded_items: Dict[str, Dict[str, Any]],
    gpu_device: torch.device,
    log_fn,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Captures (x_in, y_out) at target_mod on a cleanly unpatched model."""
    _evict_model_from_vram(model_patcher, base_model, log_fn=log_fn)
    offload_device = getattr(model_patcher, "offload_device", torch.device("cpu"))

    if arch_info.arch_id == ARCH_MINIMAX_H3:
        # MiniMax H3 Qwen3-VL layer-50 states reach absmax ~96k; always compute in fp32
        compute_dtype = torch.float32
    elif gpu_device.type == "cuda" and torch.cuda.is_bf16_supported():
        compute_dtype = torch.bfloat16
    else:
        compute_dtype = torch.float16

    captured: Dict[str, Optional[torch.Tensor]] = {"x_in": None, "y_out": None}

    def _capture_hook(module, inp, out):
        x = inp[0] if isinstance(inp, tuple) and len(inp) > 0 else inp
        y = out[0] if isinstance(out, tuple) and len(out) > 0 else out
        if isinstance(x, torch.Tensor):
            captured["x_in"] = x.detach().to(device="cpu", dtype=torch.float32)
        if isinstance(y, torch.Tensor):
            captured["y_out"] = y.detach().to(device="cpu", dtype=torch.float32)

    results: Dict[str, Dict[str, torch.Tensor]] = {}

    # Skip direct call for Krea 2 because txtfusion requires 4D unpacking in SingleStreamDiT.forward
    try_direct = (arch_info.arch_id != ARCH_KREA2)
    path_a_ok = False
    path_a_err = "skipped for Krea 2 multi-layer unpacking"

    if try_direct:
        use_minimax_preprocess = (
            arch_info.arch_id == ARCH_MINIMAX_H3
            and hasattr(dm, "preprocess_text_embeds")
        )
        if use_minimax_preprocess:
            pathway_mods = [
                getattr(dm, n)
                for n in ("condition_proj", "token_refiner")
                if hasattr(dm, n)
            ]
        else:
            pathway_mods = [getattr(dm, n) for n in pathway_names if hasattr(dm, n)]

        hook_handle = target_mod.register_forward_hook(_capture_hook)
        path_a_ok = True
        try:
            for m in pathway_mods:
                m.to(device=gpu_device)

            with torch.no_grad():
                for prompt, enc in encoded_items.items():
                    captured["x_in"] = None
                    captured["y_out"] = None
                    h = enc["cond"].to(device=gpu_device, dtype=compute_dtype)
                    if use_minimax_preprocess:
                        _ = dm.preprocess_text_embeds(h)
                    else:
                        for m in pathway_mods:
                            if not getattr(m, "comfy_cast_weights", False):
                                w_m = getattr(m, "weight", None)
                                if (
                                    isinstance(w_m, torch.Tensor)
                                    and w_m.dtype in (torch.float32, torch.bfloat16, torch.float16)
                                    and h.dtype != w_m.dtype
                                ):
                                    h = h.to(dtype=w_m.dtype)
                            out = m(h)
                            h = out[0] if isinstance(out, tuple) else out
                    if captured["x_in"] is None or captured["y_out"] is None:
                        raise RuntimeError(f"Hook on '{target_path}' did not fire during direct pathway call.")
                    results[prompt] = {
                        "x_in": captured["x_in"],
                        "y_out": captured["y_out"],
                        "mask": enc["mask"],
                    }
        except Exception as e:
            path_a_ok = False
            path_a_err = str(e)
            results.clear()
        finally:
            hook_handle.remove()
            for m in pathway_mods:
                try:
                    m.to(device=offload_device)
                except Exception:
                    pass
            mm.soft_empty_cache()

    if path_a_ok:
        log_fn(f"Text pathway capture (direct): {len(results)} unique prompts via {pathway_names} -> '{target_path}'.")
        return results

    if try_direct:
        log_fn(f"Direct pathway call fell back to early-exit apply_model hook ({path_a_err}).")
    if base_model is None:
        raise RuntimeError(f"Direct pathway unavailable ({path_a_err}) and no BaseModel available for fallback.")

    def _early_exit_hook(module, inp, out):
        _capture_hook(module, inp, out)
        raise _EarlyCaptureExit()

    block_set = {
        arch_info.block_list_name,
        "blocks",
        "layers",
        "transformer_blocks",
        "double_blocks",
        "single_blocks",
    }
    moved_children: List[nn.Module] = []
    for cname, cmod in dm.named_children():
        if cname in block_set:
            continue
        moved_children.append(cmod)
        cmod.to(device=gpu_device)

    latent_fmt = getattr(base_model, "latent_format", None)
    latent_ch = int(getattr(latent_fmt, "latent_channels", 16))
    prefers_5d = arch_info.is_video or arch_info.arch_id in (ARCH_QWEN_IMAGE, ARCH_QWEN_IMAGE_21)
    dummy_candidates = (
        [
            torch.zeros((1, latent_ch, 1, 8, 8), device=gpu_device, dtype=compute_dtype),
            torch.zeros((1, latent_ch, 8, 8), device=gpu_device, dtype=compute_dtype),
        ]
        if prefers_5d
        else [
            torch.zeros((1, latent_ch, 8, 8), device=gpu_device, dtype=compute_dtype),
            torch.zeros((1, latent_ch, 1, 8, 8), device=gpu_device, dtype=compute_dtype),
        ]
    )
    dummy_t = torch.tensor([0.5], device=gpu_device, dtype=torch.float32)

    hook_handle = target_mod.register_forward_hook(_early_exit_hook)
    try:
        with torch.no_grad():
            for prompt, enc in encoded_items.items():
                captured["x_in"] = None
                captured["y_out"] = None
                last_err: Optional[Exception] = None

                for dummy_x in dummy_candidates:
                    cond_dict: Dict[str, Any] = {
                        "cross_attn": enc["cond"].to(device=gpu_device, dtype=compute_dtype),
                        "noise": dummy_x,
                        "device": gpu_device,
                    }
                    for k, v in enc["meta"].items():
                        if k not in ("start_percent", "end_percent"):
                            cond_dict[k] = _move_cond_tree(v, gpu_device, compute_dtype)

                    c_kwargs: Dict[str, Any] = {}
                    try:
                        if hasattr(base_model, "extra_conds"):
                            try:
                                processed = base_model.extra_conds(**cond_dict)
                                for k, v in processed.items():
                                    if hasattr(v, "process_cond"):
                                        try:
                                            v = v.process_cond(batch_size=1, device=gpu_device)
                                        except TypeError:
                                            v = v.process_cond(batch_size=1)
                                    if hasattr(v, "concat") and hasattr(v, "cond"):
                                        val = v.concat([v.cond])
                                    elif hasattr(v, "cond"):
                                        val = v.cond
                                    else:
                                        val = v
                                    if k == "c_crossattn" and isinstance(val, list) and len(val) == 1:
                                        val = val[0]
                                    c_kwargs[k] = _move_cond_tree(val, gpu_device, compute_dtype)
                            except _EarlyCaptureExit:
                                raise
                            except Exception:
                                c_kwargs = {}
                        if "c_crossattn" not in c_kwargs:
                            c_kwargs["c_crossattn"] = cond_dict["cross_attn"]

                        base_model.apply_model(
                            dummy_x,
                            dummy_t,
                            transformer_options={"cond_or_uncond": [0], "sigmas": dummy_t},
                            **c_kwargs,
                        )
                    except _EarlyCaptureExit:
                        break
                    except Exception as e:
                        last_err = e
                        continue

                    if captured["x_in"] is not None and captured["y_out"] is not None:
                        break

                if captured["x_in"] is None or captured["y_out"] is None:
                    raise RuntimeError(
                        f"Early-exit hook on '{target_path}' did not fire during apply_model"
                        + (f" ({last_err})" if last_err else ".")
                    )
                results[prompt] = {
                    "x_in": captured["x_in"],
                    "y_out": captured["y_out"],
                    "mask": enc["mask"],
                }
    finally:
        hook_handle.remove()
        for cmod in moved_children:
            try:
                cmod.to(device=offload_device)
            except Exception:
                pass
        mm.soft_empty_cache()

    log_fn(f"Text pathway capture (early-exit hook): {len(results)} unique prompts -> '{target_path}'.")
    return results


# =============================================================================
# Core Linear Algebra: Pooling, Contrastive Vector, SVD Debiasing, Ridge Probe
# =============================================================================

def _pool_sequence(seq: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pools [1, L, D] (or [L, D]) over active mask positions in float32."""
    t = seq.float()
    if t.ndim == 3:
        t = t[0]
    if t.ndim == 1:
        t = t.unsqueeze(0)

    seq_len = int(t.shape[0])
    if mask is not None and int(mask.shape[0]) == seq_len and bool(mask.any()):
        active = t[mask]
    else:
        active = t
    return active.mean(dim=0), active


def _strip_shared_causal_prefix(
    neg_active: torch.Tensor,
    pos_active: torch.Tensor,
    rel_tol: float = 1e-3,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    For causal LLM encoders (e.g. Qwen3-VL-32B before MiniMax H3 token_refiner),
    identical leading prompt tokens produce bit-identical hidden states.
    Stripping that shared prefix removes dilution and prevents prefix-length leakage
    when negative and positive suffixes differ in token count.
    """
    la = int(neg_active.shape[0])
    lb = int(pos_active.shape[0])
    max_k = min(la, lb) - 1
    k = 0
    while k < max_k:
        va = neg_active[k]
        vb = pos_active[k]
        denom = max(float(va.norm().item()), float(vb.norm().item()), 1e-6)
        if float((vb - va).norm().item()) <= rel_tol * denom:
            k += 1
        else:
            break
    if k > 0 and (la - k) >= 1 and (lb - k) >= 1:
        return neg_active[k:].mean(dim=0), pos_active[k:].mean(dim=0), k
    return neg_active.mean(dim=0), pos_active.mean(dim=0), 0


def _compute_contrastive_direction(
    pair_vecs: List[Tuple[torch.Tensor, torch.Tensor]],
    debias_pair_vecs: List[Tuple[torch.Tensor, torch.Tensor]],
    debias_components: int,
    norm_reference: float,
    calibration_mode: str,
    strength_calibration: float,
    natural_diff_multiplier: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes mean contrastive direction, applies SVD orthogonal debiasing,
    and scales using either natural pole-to-pole difference or relative activation norm.
    """
    diffs = torch.stack([pos - neg for neg, pos in pair_vecs], dim=0).float()
    mu = diffs.mean(dim=0)
    mu_norm = float(mu.norm().item())
    if mu_norm < 1e-8:
        raise RuntimeError("Contrastive difference vector collapsed to zero (identical poles?).")

    diff_norms = diffs.norm(dim=-1).clamp_min(1e-8)
    cos_vals = (diffs @ mu) / (diff_norms * mu_norm)
    consistency = float(cos_vals.mean().item())
    min_cos = float(cos_vals.min().item())

    clean = mu.clone()
    used_debias_k = 0
    if debias_pair_vecs and debias_components > 0:
        d_mat = torch.stack([pos - neg for neg, pos in debias_pair_vecs], dim=0).float()
        _, s_vals, vh = torch.linalg.svd(d_mat, full_matrices=False)
        if s_vals.numel() > 0 and float(s_vals[0].item()) > 1e-7:
            valid = s_vals > (1e-4 * s_vals[0])
            k = min(int(debias_components), int(valid.sum().item()))
            if k > 0:
                basis = vh[:k]
                proj = (clean @ basis.T) @ basis
                clean = clean - proj
                used_debias_k = k

    clean_norm = float(clean.norm().item())
    residual_ratio = clean_norm / max(1e-8, mu_norm)
    if clean_norm < 1e-8:
        raise RuntimeError(
            "Debiasing removed 100% of the contrastive signal! "
            "Check that debias_pairs do not duplicate your target slider concept."
        )

    ref_safe = max(1e-6, float(norm_reference))
    if calibration_mode == "natural_diff":
        delta_final = clean * (float(natural_diff_multiplier) * float(strength_calibration))
    else:
        target_norm = 0.15 * float(strength_calibration) * ref_safe
        delta_final = clean * (target_norm / clean_norm)

    stats = {
        "consistency": consistency,
        "min_cos": min_cos,
        "raw_norm": mu_norm,
        "clean_norm": clean_norm,
        "residual_ratio": residual_ratio,
        "debias_k": float(used_debias_k),
        "norm_ref": ref_safe,
        "natural_ratio": clean_norm / ref_safe,
        "final_norm": float(delta_final.norm().item()),
        "final_ratio": float(delta_final.norm().item()) / ref_safe,
    }
    return delta_final, stats


def _fit_ridge_constant_probe(
    token_groups: List[torch.Tensor],
    max_tokens: int = 1024,
    max_probe_gain: float = 12.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Finds detector vector a in R^{d_in} such that (a^T x) ~= 1.0 for unseen active tokens x.
    Uses a contiguous pair-safe train/val split (so neg/pos twins are never split across folds)
    and guards against high-dimensional overfitting (d >> N) via probe_gain regularization.
    """
    valid_groups = [g.float() for g in token_groups if g is not None and g.ndim == 2 and g.shape[0] > 0]
    if not valid_groups:
        raise RuntimeError("No active input tokens collected for Rank-1 Pseudo-Bias Ridge probe.")

    def _subsample(mat: torch.Tensor, limit: int) -> torch.Tensor:
        if mat.shape[0] <= limit:
            return mat
        idx = torch.linspace(0, mat.shape[0] - 1, steps=limit).long()
        return mat[idx]

    n_groups = len(valid_groups)
    if n_groups >= 6:
        # Contiguous even-sized holdout keeps adjacent (neg_i, pos_i) pair twins in the same fold
        val_count = max(2, ((n_groups // 5) // 2) * 2)
        val_count = min(val_count, n_groups - 2)
        train_list = valid_groups[:-val_count]
        val_list = valid_groups[-val_count:]
    else:
        train_list = valid_groups
        val_list = valid_groups

    X_tr = _subsample(torch.cat(train_list, dim=0), max_tokens)
    X_val = _subsample(torch.cat(val_list, dim=0), max(256, max_tokens // 2))
    X_all = _subsample(torch.cat(valid_groups, dim=0), max_tokens)

    def _solve_dual_ridge(X: torch.Tensor, lam: float) -> torch.Tensor:
        M = X.shape[0]
        G = X @ X.T
        G.diagonal().add_(lam)
        ones = torch.ones((M, 1), dtype=torch.float32)
        dual = torch.linalg.solve(G, ones)
        return (X.T @ dual).squeeze(-1)

    mean_sq_norm = float((X_tr * X_tr).sum(dim=-1).mean().clamp_min(1e-6).item())
    mean_norm = float(X_tr.norm(dim=-1).mean().clamp_min(1e-6).item())
    lam_grid = [0.2, 1.0, 5.0, 25.0, 100.0, 500.0, 2000.0]

    best_lam = 25.0 * mean_sq_norm
    best_score = float("inf")
    best_val_std = 0.0

    for mult in lam_grid:
        lam = mult * mean_sq_norm
        try:
            a_cand = _solve_dual_ridge(X_tr, lam)
            tr_mean = float((X_tr @ a_cand).mean().item())
            if abs(tr_mean) < 1e-6:
                continue
            a_cand = a_cand / tr_mean
            gain = float(a_cand.norm().item()) * mean_norm
            val_preds = X_val @ a_cand
            mse = float(((val_preds - 1.0) ** 2).mean().item())
            # Penalize extreme gain (canceling high-dim weights that collapse on unseen prompts)
            gain_penalty = 0.0 if gain <= max_probe_gain else 0.05 * ((gain - max_probe_gain) ** 2)
            score = mse + gain_penalty
            if score < best_score:
                best_score = score
                best_lam = lam
                best_val_std = float(val_preds.std().item()) if val_preds.numel() > 1 else 0.0
        except Exception:
            continue

    a_final = _solve_dual_ridge(X_all, best_lam)
    all_mean = float((X_all @ a_final).mean().item())
    if abs(all_mean) < 1e-6:
        mean_x = X_all.mean(dim=0)
        a_final = mean_x / mean_x.dot(mean_x).clamp_min(1e-8)
    else:
        a_final = a_final / all_mean

    val_final = X_val @ a_final
    all_mean_norm = float(X_all.norm(dim=-1).mean().clamp_min(1e-6).item())
    probe_gain = float(a_final.norm().item()) * all_mean_norm

    stats = {
        "probe_tokens": float(X_all.shape[0]),
        "probe_lam_ratio": float(best_lam / mean_sq_norm),
        "probe_val_mean": float(val_final.mean().item()),
        "probe_val_std": float(val_final.std().item()) if val_final.numel() > 1 else best_val_std,
        "probe_norm": float(a_final.norm().item()),
        "probe_gain": probe_gain,
    }
    return a_final, stats


# =============================================================================
# MiniMax H3 Dedicated Builder (FP32 Pathway + Closed-Loop Refiner Calibration)
# =============================================================================

def _safe_call_h3_module(
    mod: nn.Module,
    x_fp32: torch.Tensor,
    fallback_dtype: torch.dtype,
) -> torch.Tensor:
    """Calls a MiniMax H3 text submodule in fp32 first, falling back to model dtype if needed."""
    try:
        out = mod(x_fp32)
        return out[0] if isinstance(out, tuple) else out
    except RuntimeError:
        out = mod(x_fp32.to(dtype=fallback_dtype))
        return out[0] if isinstance(out, tuple) else out


def _call_h3_token_refiner(
    refiner: nn.Module,
    h_cond_2d: torch.Tensor,
    fallback_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Runs MiniMax H3's token_refiner in its native 2D [L, D] layout (matching
    comfy/ldm/minimax/model.py preprocess_text_embeds), with automatic 3D fallback.
    """
    try:
        out = _safe_call_h3_module(refiner, h_cond_2d, fallback_dtype)
    except Exception:
        out = _safe_call_h3_module(refiner, h_cond_2d.unsqueeze(0), fallback_dtype)
    if out.ndim == 3:
        out = out[0]
    return out


def _build_minimax_h3_slider(
    model_patcher: Any,
    base_model: Any,
    dm: nn.Module,
    encoded_items: Dict[str, Dict[str, Any]],
    contrastive_pairs: List[Tuple[str, str]],
    debias_pairs: List[Tuple[str, str]],
    debias_components: int,
    calibration_mode: str,
    strength_calibration: float,
    injection_mode: str,
    h3_mode: str,
    gpu_device: torch.device,
    export_dtype: torch.dtype,
    log_fn,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """
    MiniMax H3 dedicated training-free steering builder:
      1. Extracts Qwen3-VL -> condition_proj -> token_refiner in fp32 (eliminates bf16
         rounding loss on 96k-scale Qwen3-VL layer-50 outliers and fp32/bf16 SDPA mismatch).
      2. Strips identical causal prefix tokens when computing the pre-refiner direction so
         long shared scene/audio prompts do not dilute or leak into the concept axis.
      3. Calibrates condition_proj.diff_b in a closed loop THROUGH token_refiner so that
         strength=1.0 produces the true target post-refiner shift at the entrance to blocks.0..49.
      4. Optionally (h3_mode='condition_proj_plus_refiner') adds a conservative Rank-1 residual
         compensation on token_refiner.blocks[-1].attn.out_proj if refiner rotation leaves
         a large orthogonal residual.
    """
    _evict_model_from_vram(model_patcher, base_model, log_fn=log_fn)
    cond_proj = getattr(dm, "condition_proj")
    token_refiner = getattr(dm, "token_refiner")
    offload_device = getattr(model_patcher, "offload_device", torch.device("cpu"))
    fallback_dtype = (
        torch.bfloat16
        if (gpu_device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )

    ref_blocks = getattr(token_refiner, "blocks", None)
    want_refiner_residual = (
        h3_mode == "condition_proj_plus_refiner"
        and isinstance(ref_blocks, nn.ModuleList)
        and len(ref_blocks) > 0
        and hasattr(ref_blocks[-1], "attn")
        and hasattr(ref_blocks[-1].attn, "out_proj")
    )

    last_block_idx = (len(ref_blocks) - 1) if isinstance(ref_blocks, nn.ModuleList) and len(ref_blocks) > 0 else -1
    last_out_proj = ref_blocks[-1].attn.out_proj if want_refiner_residual else None
    last_block_mod = ref_blocks[-1] if want_refiner_residual else None

    cond_x_active: Dict[str, torch.Tensor] = {}
    cond_y_full: Dict[str, torch.Tensor] = {}
    cond_y_active: Dict[str, torch.Tensor] = {}
    ref_y_mean: Dict[str, torch.Tensor] = {}
    ref_y_norms: List[float] = []
    cond_y_norms: List[float] = []

    pre_norm_mean: Dict[str, torch.Tensor] = {}
    out_proj_x_groups: List[torch.Tensor] = []

    hook_buf: Dict[str, Optional[torch.Tensor]] = {"out_proj_x": None, "pre_norm_y": None}
    hooks = []

    if want_refiner_residual and last_out_proj is not None and last_block_mod is not None:
        def _hook_out_proj(module, inp, out):
            x = inp[0] if isinstance(inp, tuple) and len(inp) > 0 else inp
            if isinstance(x, torch.Tensor):
                hook_buf["out_proj_x"] = x.detach().to(device="cpu", dtype=torch.float32)

        def _hook_last_block(module, inp, out):
            y = out[0] if isinstance(out, tuple) and len(out) > 0 else out
            if isinstance(y, torch.Tensor):
                hook_buf["pre_norm_y"] = y.detach().to(device="cpu", dtype=torch.float32)

        hooks.append(last_out_proj.register_forward_hook(_hook_out_proj))
        hooks.append(last_block_mod.register_forward_hook(_hook_last_block))

    try:
        cond_proj.to(device=gpu_device)
        token_refiner.to(device=gpu_device)

        # Pass 1: Extract condition_proj AND token_refiner outputs in fp32
        with torch.no_grad():
            for prompt, enc in encoded_items.items():
                mm.throw_exception_if_processing_interrupted()
                hook_buf["out_proj_x"] = None
                hook_buf["pre_norm_y"] = None

                x_in_2d = enc["cond"][0].to(device=gpu_device, dtype=torch.float32)
                h_cond_2d = _safe_call_h3_module(cond_proj, x_in_2d, fallback_dtype)
                h_ref_2d = _call_h3_token_refiner(token_refiner, h_cond_2d.float(), fallback_dtype)

                mask = enc["mask"]
                _, x_act = _pool_sequence(x_in_2d.detach().cpu(), mask)
                h_cond_cpu = h_cond_2d.detach().to(device="cpu", dtype=torch.float32)
                _, c_act = _pool_sequence(h_cond_cpu, mask)
                r_mean, r_act = _pool_sequence(h_ref_2d.detach().cpu(), mask)

                cond_x_active[prompt] = x_act
                cond_y_full[prompt] = h_cond_cpu
                cond_y_active[prompt] = c_act
                ref_y_mean[prompt] = r_mean
                cond_y_norms.append(float(c_act.norm(dim=-1).mean().item()))
                ref_y_norms.append(float(r_act.norm(dim=-1).mean().item()))

                if want_refiner_residual:
                    if hook_buf["pre_norm_y"] is not None:
                        pn_mean, _ = _pool_sequence(hook_buf["pre_norm_y"], mask)
                        pre_norm_mean[prompt] = pn_mean
                    if hook_buf["out_proj_x"] is not None:
                        _, op_act = _pool_sequence(hook_buf["out_proj_x"], mask)
                        out_proj_x_groups.append(op_act)

        for h in hooks:
            h.remove()
        hooks.clear()

        # Pass 2: Compute prefix-stripped pre-refiner direction (condition_proj space)
        cond_pair_vecs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        stripped_counts: List[int] = []
        for a, b in contrastive_pairs:
            va, vb, k_strip = _strip_shared_causal_prefix(cond_y_active[a], cond_y_active[b])
            cond_pair_vecs.append((va, vb))
            stripped_counts.append(k_strip)

        cond_debias_vecs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for a, b in debias_pairs:
            if a in cond_y_active and b in cond_y_active:
                va, vb, _ = _strip_shared_causal_prefix(cond_y_active[a], cond_y_active[b])
                cond_debias_vecs.append((va, vb))

        cond_ref_norm = sum(cond_y_norms) / max(1, len(cond_y_norms))
        # Natural pre-refiner diff (1.0x full pole-to-pole as initial calibration scale)
        delta_cond_init, cond_stats = _compute_contrastive_direction(
            pair_vecs=cond_pair_vecs,
            debias_pair_vecs=cond_debias_vecs,
            debias_components=debias_components,
            norm_reference=cond_ref_norm,
            calibration_mode=calibration_mode,
            strength_calibration=strength_calibration,
            natural_diff_multiplier=1.0,
        )

        # Pass 3: Compute true post-refiner target shift (DiT entrance, after final_norm)
        ref_pair_vecs = [(ref_y_mean[a], ref_y_mean[b]) for a, b in contrastive_pairs]
        ref_debias_vecs = [(ref_y_mean[a], ref_y_mean[b]) for a, b in debias_pairs if a in ref_y_mean and b in ref_y_mean]
        ref_norm_avg = sum(ref_y_norms) / max(1, len(ref_y_norms))
        delta_ref_target, ref_stats = _compute_contrastive_direction(
            pair_vecs=ref_pair_vecs,
            debias_pair_vecs=ref_debias_vecs,
            debias_components=debias_components,
            norm_reference=ref_norm_avg,
            calibration_mode=calibration_mode,
            strength_calibration=strength_calibration,
            natural_diff_multiplier=1.0,
        )

        # Pass 4: Closed-loop symmetric calibration of condition_proj.diff_b THROUGH token_refiner
        u_cond = (delta_cond_init / delta_cond_init.norm().clamp_min(1e-8)).to(device=gpu_device, dtype=torch.float32)
        target_ref_norm = float(delta_ref_target.norm().item())
        u_ref = delta_ref_target / max(target_ref_norm, 1e-8)

        # Sample up to 8 balanced prompts (neg & pos) for fast closed-loop probing
        cal_prompts: List[str] = []
        for a, b in contrastive_pairs[:4]:
            if a not in cal_prompts:
                cal_prompts.append(a)
            if b not in cal_prompts:
                cal_prompts.append(b)
        cal_tensors = [
            (cond_y_full[p].to(device=gpu_device, dtype=torch.float32), encoded_items[p]["mask"])
            for p in cal_prompts
        ]

        s_init = float(delta_cond_init.norm().item())
        s_max = max(s_init * 12.0, 1.5 * cond_ref_norm)
        s_min = max(1e-5, 1e-4 * cond_ref_norm)
        s_cur = max(s_min, min(s_init, s_max))

        transfer_cos = 0.0
        achieved_proj = 0.0
        achieved_norm = 0.0
        sign_flipped = False

        with torch.no_grad():
            for it in range(5):
                mm.throw_exception_if_processing_interrupted()
                shift = u_cond * s_cur
                diffs_ref: List[torch.Tensor] = []
                for h_base, mask in cal_tensors:
                    y_pos = _call_h3_token_refiner(token_refiner, h_base + shift, fallback_dtype)
                    y_neg = _call_h3_token_refiner(token_refiner, h_base - shift, fallback_dtype)
                    m_pos, _ = _pool_sequence(y_pos.detach().cpu(), mask)
                    m_neg, _ = _pool_sequence(y_neg.detach().cpu(), mask)
                    diffs_ref.append(0.5 * (m_pos - m_neg))

                mean_induced = torch.stack(diffs_ref, dim=0).mean(dim=0)
                proj = float(torch.dot(mean_induced, u_ref).item())
                if it == 0 and proj < 0.0:
                    u_cond = -u_cond
                    mean_induced = -mean_induced
                    proj = -proj
                    sign_flipped = True

                achieved_proj = proj
                achieved_norm = float(mean_induced.norm().item())
                transfer_cos = proj / max(achieved_norm, 1e-8)

                if proj < 1e-6 or target_ref_norm < 1e-8:
                    break
                ratio = target_ref_norm / proj
                if abs(ratio - 1.0) <= 0.04:
                    break
                step_mult = max(0.25, min(4.0, ratio))
                s_next = max(s_min, min(s_cur * step_mult, s_max))
                if abs(s_next - s_cur) <= 1e-5 * max(1.0, s_cur):
                    s_cur = s_next
                    break
                s_cur = s_next

        delta_b_cond = (u_cond * s_cur).detach().to(device="cpu", dtype=torch.float32)
        gain_mult = s_cur / max(s_init, 1e-8)

        # Optional 2nd layer: residual compensation on token_refiner.blocks[-1].attn.out_proj
        residual_patch: Dict[str, torch.Tensor] = {}
        residual_log = ""
        if want_refiner_residual and last_out_proj is not None and last_block_mod is not None and len(pre_norm_mean) == len(encoded_items):
            if transfer_cos < 0.85 and out_proj_x_groups:
                pn_pair_vecs = [(pre_norm_mean[a], pre_norm_mean[b]) for a, b in contrastive_pairs]
                pn_debias_vecs = [(pre_norm_mean[a], pre_norm_mean[b]) for a, b in debias_pairs if a in pre_norm_mean and b in pre_norm_mean]
                pn_ref_norm = sum(float(v.norm().item()) for v in pre_norm_mean.values()) / max(1, len(pre_norm_mean))
                delta_pn_target, _ = _compute_contrastive_direction(
                    pair_vecs=pn_pair_vecs,
                    debias_pair_vecs=pn_debias_vecs,
                    debias_components=debias_components,
                    norm_reference=pn_ref_norm,
                    calibration_mode=calibration_mode,
                    strength_calibration=strength_calibration,
                    natural_diff_multiplier=1.0,
                )

                # Measure pre-norm shift already achieved by condition_proj.diff_b
                pn_buf: Dict[str, Optional[torch.Tensor]] = {"y": None}

                def _hook_pn(module, inp, out):
                    y = out[0] if isinstance(out, tuple) and len(out) > 0 else out
                    if isinstance(y, torch.Tensor):
                        pn_buf["y"] = y.detach().to(device="cpu", dtype=torch.float32)

                h_pn = last_block_mod.register_forward_hook(_hook_pn)
                try:
                    shift_gpu = delta_b_cond.to(device=gpu_device, dtype=torch.float32)
                    pn_induced_list: List[torch.Tensor] = []
                    with torch.no_grad():
                        for h_base, mask in cal_tensors:
                            pn_buf["y"] = None
                            _ = _call_h3_token_refiner(token_refiner, h_base + shift_gpu, fallback_dtype)
                            y_p = pn_buf["y"]
                            pn_buf["y"] = None
                            _ = _call_h3_token_refiner(token_refiner, h_base - shift_gpu, fallback_dtype)
                            y_m = pn_buf["y"]
                            if y_p is not None and y_m is not None:
                                mp, _ = _pool_sequence(y_p, mask)
                                mm_v, _ = _pool_sequence(y_m, mask)
                                pn_induced_list.append(0.5 * (mp - mm_v))
                finally:
                    h_pn.remove()

                if pn_induced_list:
                    delta_pn_induced = torch.stack(pn_induced_list, dim=0).mean(dim=0)
                    # Project out what condition_proj already achieves; damp to 0.65 for stability
                    delta_resid = (delta_pn_target - delta_pn_induced) * 0.65
                    resid_rel = float(delta_resid.norm().item()) / max(float(delta_pn_target.norm().item()), 1e-8)
                    if resid_rel > 0.12:
                        out_proj_path = f"token_refiner.blocks.{last_block_idx}.attn.out_proj"
                        res_prefix = _find_working_key_prefix(model_patcher, out_proj_path, delta_resid, is_diff_b=False)
                        if res_prefix is not None:
                            a_res, res_probe_stats = _fit_ridge_constant_probe(out_proj_x_groups, max_probe_gain=6.0)
                            residual_patch[f"{res_prefix}.lora_down.weight"] = (
                                a_res.unsqueeze(0).to(device="cpu", dtype=export_dtype).contiguous()
                            )
                            residual_patch[f"{res_prefix}.lora_up.weight"] = (
                                delta_resid.unsqueeze(1).to(device="cpu", dtype=export_dtype).contiguous()
                            )
                            residual_patch[f"{res_prefix}.alpha"] = torch.tensor(1.0, dtype=torch.float32)
                            residual_log = (
                                f"MiniMax H3 Layer 2 (refiner residual): injected Rank-1 '{res_prefix}' "
                                f"(resid_ratio={resid_rel:.2f}, probe_val={res_probe_stats['probe_val_mean']:.3f} "
                                f"+/- {res_probe_stats['probe_val_std']:.3f}, gain={res_probe_stats['probe_gain']:.2f})"
                            )
    finally:
        for h in hooks:
            try:
                h.remove()
            except Exception:
                pass
        for m in (cond_proj, token_refiner):
            try:
                m.to(device=offload_device)
            except Exception:
                pass
        mm.soft_empty_cache()

    # Build primary condition_proj patch
    target_path = "condition_proj"
    target_bias = getattr(cond_proj, "bias", None)
    has_bias = target_bias is not None
    bias_norm_val = (
        float(target_bias.detach().float().norm().item())
        if isinstance(target_bias, torch.Tensor)
        else 0.0
    )

    effective_mode = injection_mode
    if effective_mode == "auto":
        effective_mode = "diff_b" if has_bias else "rank1_pseudo_bias"
    elif effective_mode == "diff_b" and not has_bias:
        log_fn("MiniMax H3 'condition_proj' has bias=None. Switching to 'rank1_pseudo_bias'.")
        effective_mode = "rank1_pseudo_bias"

    lora_dict: Dict[str, torch.Tensor] = {}
    key_prefix = f"diffusion_model.{target_path}"
    if effective_mode == "diff_b":
        verified_prefix = _find_working_key_prefix(model_patcher, target_path, delta_b_cond, is_diff_b=True)
        if verified_prefix is not None:
            key_prefix = verified_prefix
        elif injection_mode == "auto":
            log_fn("WARNING: ModelPatcher rejected 'condition_proj.diff_b'; falling back to 'rank1_pseudo_bias'.")
            effective_mode = "rank1_pseudo_bias"

    stats: Dict[str, float] = {
        "consistency": ref_stats["consistency"],
        "min_cos": ref_stats["min_cos"],
        "raw_norm": ref_stats["raw_norm"],
        "clean_norm": ref_stats["clean_norm"],
        "residual_ratio": cond_stats["residual_ratio"],
        "debias_k": cond_stats["debias_k"],
        "norm_ref": ref_stats["norm_ref"],
        "natural_ratio": ref_stats["natural_ratio"],
        "final_norm": float(delta_b_cond.norm().item()),
        "final_ratio": achieved_norm / max(ref_stats["norm_ref"], 1e-6),
        "base_bias_norm": bias_norm_val,
    }

    if effective_mode == "diff_b":
        lora_dict[f"{key_prefix}.diff_b"] = delta_b_cond.to(device="cpu", dtype=export_dtype).contiguous()
        log_fn(
            f"MiniMax H3 primary steering: '{key_prefix}.diff_b' shape={tuple(delta_b_cond.shape)} "
            f"(avg_prefix_stripped={sum(stripped_counts)/max(1, len(stripped_counts)):.1f} toks)"
        )
    else:
        verified_prefix = _find_working_key_prefix(model_patcher, target_path, delta_b_cond, is_diff_b=False)
        if verified_prefix is not None:
            key_prefix = verified_prefix
        x_groups_ordered = [cond_x_active[p] for p in encoded_items.keys()]
        a_probe, probe_stats = _fit_ridge_constant_probe(x_groups_ordered)
        stats.update(probe_stats)
        lora_dict[f"{key_prefix}.lora_down.weight"] = (
            a_probe.unsqueeze(0).to(device="cpu", dtype=export_dtype).contiguous()
        )
        lora_dict[f"{key_prefix}.lora_up.weight"] = (
            delta_b_cond.unsqueeze(1).to(device="cpu", dtype=export_dtype).contiguous()
        )
        lora_dict[f"{key_prefix}.alpha"] = torch.tensor(1.0, dtype=torch.float32)
        log_fn(
            f"MiniMax H3 primary steering (Rank-1): '{key_prefix}' | "
            f"probe_val={probe_stats['probe_val_mean']:.3f} +/- {probe_stats['probe_val_std']:.3f} "
            f"(gain={probe_stats['probe_gain']:.2f})"
        )

    if residual_patch:
        lora_dict.update(residual_patch)
        log_fn(residual_log)

    log_fn(
        f"MiniMax H3 Refiner Calibration: transfer_cos={transfer_cos:.3f}"
        + (" [sign_aligned]" if sign_flipped else "")
        + f" | gain={gain_mult:.2f}x | pre_delta={s_cur:.2f} (init={s_init:.2f}) | "
        f"post_proj={achieved_proj:.3f} / target={target_ref_norm:.3f} "
        f"(pre_cos={cond_stats['consistency']:.3f}, post_cos={ref_stats['consistency']:.3f})"
    )
    return lora_dict, stats


# =============================================================================
# Flux.1 Dev Pooled CLIP-L vector_in Steering Helper
# =============================================================================

def _build_flux1_vector_in_patch(
    model_patcher: Any,
    dm: nn.Module,
    encoded_items: Dict[str, Dict[str, Any]],
    contrastive_pairs: List[Tuple[str, str]],
    debias_pairs: List[Tuple[str, str]],
    debias_components: int,
    calibration_mode: str,
    strength_calibration: float,
    injection_mode: str,
    gpu_device: torch.device,
    export_dtype: torch.dtype,
    log_fn,
) -> Dict[str, torch.Tensor]:
    """
    Steers Flux.1 Dev's CLIP-L pooled pathway (`vector_in.out_layer`) in addition to `txt_in`.
    Because `vector_in` drives global AdaLN modulation across all 57 blocks, adding its
    natural contrastive delta significantly improves lighting/style/aesthetic sliders.
    """
    vec_mod = getattr(dm, "vector_in", None)
    if vec_mod is None or isinstance(vec_mod, nn.Identity):
        return {}

    vec_linears = collect_linear_layers(vec_mod, prefix="vector_in")
    if not vec_linears:
        return {}
    if not all(enc.get("pooled") is not None for enc in encoded_items.values()):
        return {}

    target_path, target_lin = vec_linears[-1]
    offload_device = getattr(model_patcher, "offload_device", torch.device("cpu"))
    compute_dtype = (
        torch.bfloat16
        if (gpu_device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    captured: Dict[str, Optional[torch.Tensor]] = {"x_in": None, "y_out": None}

    def _hook(module, inp, out):
        x = inp[0] if isinstance(inp, tuple) and len(inp) > 0 else inp
        y = out[0] if isinstance(out, tuple) and len(out) > 0 else out
        if isinstance(x, torch.Tensor):
            captured["x_in"] = x.detach().to(device="cpu", dtype=torch.float32)
        if isinstance(y, torch.Tensor):
            captured["y_out"] = y.detach().to(device="cpu", dtype=torch.float32)

    pooled_y: Dict[str, torch.Tensor] = {}
    x_in_groups: List[torch.Tensor] = []
    y_norms: List[float] = []

    handle = target_lin.register_forward_hook(_hook)
    try:
        vec_mod.to(device=gpu_device)
        with torch.no_grad():
            for prompt, enc in encoded_items.items():
                captured["x_in"] = None
                captured["y_out"] = None
                p_in = enc["pooled"].to(device=gpu_device, dtype=compute_dtype)
                if p_in.ndim == 1:
                    p_in = p_in.unsqueeze(0)
                _ = vec_mod(p_in)
                if captured["y_out"] is None or captured["x_in"] is None:
                    return {}
                yv = captured["y_out"].reshape(-1)
                xv = captured["x_in"].reshape(1, -1)
                pooled_y[prompt] = yv
                x_in_groups.append(xv)
                y_norms.append(float(yv.norm().item()))
    except Exception as e:
        log_fn(f"Skipping Flux.1 Dev vector_in steering ({e}).")
        return {}
    finally:
        handle.remove()
        try:
            vec_mod.to(device=offload_device)
        except Exception:
            pass
        mm.soft_empty_cache()

    y_pair_vecs = [(pooled_y[a], pooled_y[b]) for a, b in contrastive_pairs]
    y_debias_vecs = [(pooled_y[a], pooled_y[b]) for a, b in debias_pairs if a in pooled_y and b in pooled_y]
    y_ref_norm = sum(y_norms) / max(1, len(y_norms))

    try:
        delta_vec, v_stats = _compute_contrastive_direction(
            pair_vecs=y_pair_vecs,
            debias_pair_vecs=y_debias_vecs,
            debias_components=debias_components,
            norm_reference=y_ref_norm,
            calibration_mode=calibration_mode,
            strength_calibration=strength_calibration,
        )
    except Exception as e:
        log_fn(f"Skipping Flux.1 Dev vector_in steering ({e}).")
        return {}

    has_bias = getattr(target_lin, "bias", None) is not None
    use_diff_b = (injection_mode == "diff_b") or (injection_mode == "auto" and has_bias)

    patch: Dict[str, torch.Tensor] = {}
    if use_diff_b and has_bias:
        prefix = _find_working_key_prefix(model_patcher, target_path, delta_vec, is_diff_b=True)
        if prefix is not None:
            patch[f"{prefix}.diff_b"] = delta_vec.to(device="cpu", dtype=export_dtype).contiguous()
            log_fn(
                f"Flux.1 Dev pooled stream: injected '{prefix}.diff_b' "
                f"(consistency={v_stats['consistency']:.3f}, delta={v_stats['final_norm']:.3f})"
            )
            return patch

    prefix = _find_working_key_prefix(model_patcher, target_path, delta_vec, is_diff_b=False)
    if prefix is not None:
        a_probe, _ = _fit_ridge_constant_probe(x_in_groups)
        patch[f"{prefix}.lora_down.weight"] = a_probe.unsqueeze(0).to(device="cpu", dtype=export_dtype).contiguous()
        patch[f"{prefix}.lora_up.weight"] = delta_vec.unsqueeze(1).to(device="cpu", dtype=export_dtype).contiguous()
        patch[f"{prefix}.alpha"] = torch.tensor(1.0, dtype=torch.float32)
        log_fn(
            f"Flux.1 Dev pooled stream: injected Rank-1 '{prefix}' "
            f"(consistency={v_stats['consistency']:.3f}, delta={v_stats['final_norm']:.3f})"
        )
    return patch


# =============================================================================
# Unified UNet Builder (SDXL / Pony / Illustrious + SD 1.5)
# =============================================================================

def _build_unet_slider(
    dm: nn.Module,
    arch_info: ModelArchInfo,
    encoded_items: Dict[str, Dict[str, Any]],
    contrastive_pairs: List[Tuple[str, str]],
    debias_pairs: List[Tuple[str, str]],
    debias_components: int,
    calibration_mode: str,
    strength_calibration: float,
    injection_mode: str,
    unet_scope: str,
    export_dtype: torch.dtype,
    log_fn,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """
    Constructs an UNet-only slider for SDXL (Pony/Illustrious) and SD 1.5 using:
      - Exact cross-attention Value-identity: delta_b_out = W_out @ (W_v @ delta_c) -> attn2.to_out.0.diff_b
        (or Rank-1 Pseudo-Bias on attn2.to_v if injection_mode == 'rank1_pseudo_bias')
      - On SDXL only: exact pooled CLIP-G slice shift -> label_emb.0.0.diff_b
    """
    pooled_c: Dict[str, torch.Tensor] = {}
    active_c_groups: List[torch.Tensor] = []
    c_norms: List[float] = []

    pooled_p: Dict[str, torch.Tensor] = {}
    p_norms: List[float] = []

    for prompt, enc in encoded_items.items():
        c_vec, c_active = _pool_sequence(enc["cond"], enc["mask"])
        pooled_c[prompt] = c_vec
        active_c_groups.append(c_active)
        c_norms.append(float(c_active.norm(dim=-1).mean().item()))

        if enc["pooled"] is not None:
            pv = enc["pooled"].reshape(-1).float()
            pooled_p[prompt] = pv
            p_norms.append(float(pv.norm().item()))

    c_pair_vecs = [(pooled_c[a], pooled_c[b]) for a, b in contrastive_pairs]
    c_debias_vecs = [(pooled_c[a], pooled_c[b]) for a, b in debias_pairs if a in pooled_c and b in pooled_c]
    c_ref_norm = sum(c_norms) / max(1, len(c_norms))

    delta_c, stats = _compute_contrastive_direction(
        pair_vecs=c_pair_vecs,
        debias_pair_vecs=c_debias_vecs,
        debias_components=debias_components,
        norm_reference=c_ref_norm,
        calibration_mode=calibration_mode,
        strength_calibration=strength_calibration,
    )

    delta_p: Optional[torch.Tensor] = None
    allow_label_emb = (
        arch_info.arch_id == ARCH_SDXL
        and unet_scope == "all_attn2_and_label"
        and hasattr(dm, "label_emb")
        and len(pooled_p) == len(encoded_items)
    )
    if allow_label_emb:
        p_pair_vecs = [(pooled_p[a], pooled_p[b]) for a, b in contrastive_pairs]
        p_debias_vecs = [(pooled_p[a], pooled_p[b]) for a, b in debias_pairs if a in pooled_p and b in pooled_p]
        p_ref_norm = sum(p_norms) / max(1, len(p_norms))
        try:
            delta_p, p_stats = _compute_contrastive_direction(
                pair_vecs=p_pair_vecs,
                debias_pair_vecs=p_debias_vecs,
                debias_components=debias_components,
                norm_reference=p_ref_norm,
                calibration_mode=calibration_mode,
                strength_calibration=strength_calibration,
            )
            stats["pooled_consistency"] = p_stats["consistency"]
        except Exception as e:
            log_fn(f"Skipping SDXL label_emb shift: {e}")

    use_rank1_v = (injection_mode == "rank1_pseudo_bias")
    a_probe: Optional[torch.Tensor] = None
    if use_rank1_v:
        a_probe, probe_stats = _fit_ridge_constant_probe(active_c_groups)
        stats.update(probe_stats)

    lora_dict: Dict[str, torch.Tensor] = {}
    cpu = torch.device("cpu")
    attn2_count = 0

    for mod_name, mod in dm.named_modules():
        if not mod_name.endswith(".attn2"):
            continue
        if unet_scope == "mid_and_out_only" and mod_name.startswith("input_blocks."):
            continue

        to_v = getattr(mod, "to_v", None)
        to_out = getattr(mod, "to_out", None)
        to_out_0 = to_out[0] if isinstance(to_out, (nn.Sequential, nn.ModuleList)) and len(to_out) > 0 else to_out
        if to_v is None or to_out_0 is None:
            continue

        w_v, _ = _dequantize_linear_weight(to_v, cpu, torch.float32)
        if w_v.shape[1] != delta_c.shape[0]:
            continue

        delta_v = torch.matmul(w_v, delta_c)

        if use_rank1_v and a_probe is not None:
            key_base = f"diffusion_model.{mod_name}.to_v"
            lora_dict[f"{key_base}.lora_down.weight"] = a_probe.unsqueeze(0).to(dtype=export_dtype).contiguous()
            lora_dict[f"{key_base}.lora_up.weight"] = delta_v.unsqueeze(1).to(dtype=export_dtype).contiguous()
            lora_dict[f"{key_base}.alpha"] = torch.tensor(1.0, dtype=torch.float32)
            attn2_count += 1
        else:
            if getattr(to_out_0, "bias", None) is None:
                continue
            w_out, _ = _dequantize_linear_weight(to_out_0, cpu, torch.float32)
            if w_out.shape[1] != delta_v.shape[0]:
                continue
            delta_b_out = torch.matmul(w_out, delta_v)
            lora_dict[f"diffusion_model.{mod_name}.to_out.0.diff_b"] = (
                delta_b_out.to(dtype=export_dtype).contiguous()
            )
            attn2_count += 1

    label_patched = False
    if delta_p is not None and hasattr(dm, "label_emb"):
        label_linears = collect_linear_layers(dm.label_emb, prefix="label_emb")
        if label_linears:
            lbl_path, lbl_mod = label_linears[0]
            w_lbl, b_lbl = _dequantize_linear_weight(lbl_mod, cpu, torch.float32)
            p_dim = int(delta_p.shape[0])
            if b_lbl is not None and w_lbl.shape[1] >= p_dim:
                delta_b_lbl = torch.matmul(w_lbl[:, :p_dim], delta_p)
                lora_dict[f"diffusion_model.{lbl_path}.diff_b"] = (
                    delta_b_lbl.to(dtype=export_dtype).contiguous()
                )
                label_patched = True

    if not lora_dict:
        raise RuntimeError(
            f"{arch_info.display_name} slider builder produced 0 tensors (no matching attn2 layers found)."
        )

    log_fn(
        f"{arch_info.display_name} UNet slider built: {attn2_count} attn2 layers "
        f"({'Rank-1 to_v' if use_rank1_v else 'Value-identity to_out.0.diff_b'})"
        + (" + label_emb.0.0.diff_b" if label_patched else "")
        + f" | scope={unet_scope}"
    )
    return lora_dict, stats


# =============================================================================
# Main ComfyUI Node: Trolljump Concept Slider Generator
# =============================================================================

class LoRA_Concept_Slider:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "model_type": (MODEL_TYPE_CHOICES, {"default": "Auto"}),
                "contrastive_pairs": (
                    "STRING",
                    {
                        "default": DEFAULT_CONTRASTIVE_PAIRS,
                        "multiline": True,
                    },
                ),
                "calibration_mode": (
                    ["natural_diff", "relative_norm"],
                    {"default": "natural_diff"},
                ),
                "strength_calibration": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.05,
                        "max": 10.0,
                        "step": 0.05,
                        "round": 0.01,
                    },
                ),
                "auto_length_debias": ("BOOLEAN", {"default": True}),
                "debias_components": ("INT", {"default": 4, "min": 0, "max": 32, "step": 1}),
                "injection_mode": (
                    ["auto", "rank1_pseudo_bias", "diff_b"],
                    {"default": "auto"},
                ),
                "sdxl_scope": (
                    ["all_attn2_and_label", "mid_and_out_only", "attn2_only"],
                    {"default": "all_attn2_and_label"},
                ),
                "save_dtype": (["fp32", "bf16", "fp16"], {"default": "fp32"}),
            },
            "optional": {
                "debias_pairs": (
                    "STRING",
                    {
                        "default": DEFAULT_DEBIAS_PAIRS,
                        "multiline": True,
                    },
                ),
                "minimax_h3_mode": (
                    ["condition_proj_calibrated", "condition_proj_plus_refiner"],
                    {"default": "condition_proj_calibrated"},
                ),
            },
        }

    RETURN_TYPES = ("LORA_MODEL", "STRING")
    RETURN_NAMES = ("lora", "log")
    FUNCTION = "generate_slider"
    CATEGORY = "advanced/training/Trolljump"

    def generate_slider(
        self,
        model,
        clip,
        model_type: str,
        contrastive_pairs: str,
        calibration_mode: str,
        strength_calibration: float,
        auto_length_debias: bool,
        debias_components: int,
        injection_mode: str,
        sdxl_scope: str,
        save_dtype: str,
        debias_pairs: str = "",
        minimax_h3_mode: str = "condition_proj_calibrated",
    ):
        t0 = time.time()
        log_lines: List[str] = []

        def _log(msg: str):
            print(f"[Trolljump Concept Slider] {msg}")
            log_lines.append(msg)

        # 1. Detect / resolve model architecture
        arch_info: ModelArchInfo = detect_model_architecture(model, override=model_type)
        base_model, dm, _ = unwrap_model(model)
        if dm is None:
            raise RuntimeError("Could not unwrap diffusion_model from input MODEL.")

        _log(f"Architecture: {arch_info.summary()}")
        if arch_info.arch_id == ARCH_UNKNOWN:
            raise RuntimeError(
                f"Could not auto-detect architecture for '{arch_info.diffusion_model_class}'. "
                f"Please select 'model_type' manually."
            )

        # 2. Parse prompt pairs
        c_pairs = _parse_prompt_pairs(contrastive_pairs)
        if not c_pairs:
            raise ValueError(
                "No valid contrastive pairs found. Use 'negative_pole || positive_pole' (one pair per line)."
            )

        d_pairs: List[Tuple[str, str]] = []
        if auto_length_debias:
            d_pairs.extend(AUTO_PHRASING_DEBIAS_PAIRS)
        d_pairs.extend(_parse_prompt_pairs(debias_pairs))

        unique_prompts: List[str] = []
        seen: set = set()
        for a, b in c_pairs + d_pairs:
            for p in (a, b):
                if p not in seen:
                    seen.add(p)
                    unique_prompts.append(p)

        _log(
            f"Prompts: {len(c_pairs)} contrastive pairs + {len(d_pairs)} debias pairs "
            f"({len(unique_prompts)} unique strings)."
        )

        # 3. Encode all unique prompts with CLIP -> CPU cache
        is_unet = arch_info.arch_id in (ARCH_SDXL, ARCH_SD15)
        encoded_items: Dict[str, Dict[str, Any]] = {}
        with torch.no_grad():
            for prompt in unique_prompts:
                mm.throw_exception_if_processing_interrupted()
                encoded_items[prompt] = _encode_prompt_cached(clip, prompt, is_clip77=is_unet)

        dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
        export_dtype = dtype_map.get(save_dtype, torch.float32)

        # 4. Branch by architecture family
        lora_dict: Dict[str, torch.Tensor] = {}
        stats: Dict[str, float] = {}

        if is_unet:
            _evict_model_from_vram(model, base_model, log_fn=_log)
            lora_dict, stats = _build_unet_slider(
                dm=dm,
                arch_info=arch_info,
                encoded_items=encoded_items,
                contrastive_pairs=c_pairs,
                debias_pairs=d_pairs,
                debias_components=debias_components,
                calibration_mode=calibration_mode,
                strength_calibration=strength_calibration,
                injection_mode=injection_mode,
                unet_scope=sdxl_scope,
                export_dtype=export_dtype,
                log_fn=_log,
            )
        elif (
            arch_info.arch_id == ARCH_MINIMAX_H3
            and hasattr(dm, "condition_proj")
            and hasattr(dm, "token_refiner")
        ):
            gpu_device = mm.get_torch_device()
            lora_dict, stats = _build_minimax_h3_slider(
                model_patcher=model,
                base_model=base_model,
                dm=dm,
                encoded_items=encoded_items,
                contrastive_pairs=c_pairs,
                debias_pairs=d_pairs,
                debias_components=debias_components,
                calibration_mode=calibration_mode,
                strength_calibration=strength_calibration,
                injection_mode=injection_mode,
                h3_mode=minimax_h3_mode,
                gpu_device=gpu_device,
                export_dtype=export_dtype,
                log_fn=_log,
            )
        else:
            pathway_names, target_path, target_mod = _select_dit_injection_target(dm, arch_info)
            target_bias = getattr(target_mod, "bias", None)
            has_bias = target_bias is not None
            bias_norm_val = (
                float(target_bias.detach().float().norm().item())
                if isinstance(target_bias, torch.Tensor)
                else 0.0
            )

            gpu_device = mm.get_torch_device()
            activations = _extract_pathway_activations(
                model_patcher=model,
                base_model=base_model,
                dm=dm,
                arch_info=arch_info,
                pathway_names=pathway_names,
                target_path=target_path,
                target_mod=target_mod,
                encoded_items=encoded_items,
                gpu_device=gpu_device,
                log_fn=_log,
            )

            pooled_y: Dict[str, torch.Tensor] = {}
            x_in_groups: List[torch.Tensor] = []
            y_norms: List[float] = []

            for prompt, act in activations.items():
                y_mean, y_active = _pool_sequence(act["y_out"], act["mask"])
                _, x_active = _pool_sequence(act["x_in"], act["mask"])
                pooled_y[prompt] = y_mean
                x_in_groups.append(x_active)
                y_norms.append(float(y_active.norm(dim=-1).mean().item()))

            y_pair_vecs = [(pooled_y[a], pooled_y[b]) for a, b in c_pairs]
            y_debias_vecs = [(pooled_y[a], pooled_y[b]) for a, b in d_pairs if a in pooled_y and b in pooled_y]
            y_ref_norm = sum(y_norms) / max(1, len(y_norms))

            delta_b, stats = _compute_contrastive_direction(
                pair_vecs=y_pair_vecs,
                debias_pair_vecs=y_debias_vecs,
                debias_components=debias_components,
                norm_reference=y_ref_norm,
                calibration_mode=calibration_mode,
                strength_calibration=strength_calibration,
            )
            stats["base_bias_norm"] = bias_norm_val

            effective_mode = injection_mode
            if effective_mode == "auto":
                effective_mode = "diff_b" if has_bias else "rank1_pseudo_bias"
            elif effective_mode == "diff_b" and not has_bias:
                _log(f"Target layer '{target_path}' has bias=None. Switching to 'rank1_pseudo_bias'.")
                effective_mode = "rank1_pseudo_bias"

            key_prefix = f"diffusion_model.{target_path}"
            if effective_mode == "diff_b":
                verified_prefix = _find_working_key_prefix(model, target_path, delta_b, is_diff_b=True)
                if verified_prefix is not None:
                    key_prefix = verified_prefix
                elif injection_mode == "auto":
                    _log(
                        f"WARNING: ComfyUI ModelPatcher rejected '.diff_b' for '{target_path}'. "
                        f"Auto-falling back to 'rank1_pseudo_bias' for guaranteed loader compatibility."
                    )
                    effective_mode = "rank1_pseudo_bias"

            if effective_mode == "diff_b":
                lora_dict[f"{key_prefix}.diff_b"] = delta_b.to(device="cpu", dtype=export_dtype).contiguous()
                _log(f"Injected bias steering tensor: '{key_prefix}.diff_b' shape={tuple(delta_b.shape)}")
            else:
                verified_prefix = _find_working_key_prefix(model, target_path, delta_b, is_diff_b=False)
                if verified_prefix is not None:
                    key_prefix = verified_prefix
                a_probe, probe_stats = _fit_ridge_constant_probe(x_in_groups)
                stats.update(probe_stats)
                lora_dict[f"{key_prefix}.lora_down.weight"] = (
                    a_probe.unsqueeze(0).to(device="cpu", dtype=export_dtype).contiguous()
                )
                lora_dict[f"{key_prefix}.lora_up.weight"] = (
                    delta_b.unsqueeze(1).to(device="cpu", dtype=export_dtype).contiguous()
                )
                lora_dict[f"{key_prefix}.alpha"] = torch.tensor(1.0, dtype=torch.float32)
                _log(
                    f"Injected Rank-1 Pseudo-Bias LoRA: '{key_prefix}' "
                    f"down={tuple(lora_dict[f'{key_prefix}.lora_down.weight'].shape)} "
                    f"up={tuple(lora_dict[f'{key_prefix}.lora_up.weight'].shape)} | "
                    f"probe_val={probe_stats['probe_val_mean']:.3f} +/- {probe_stats['probe_val_std']:.3f} "
                    f"(gain={probe_stats['probe_gain']:.2f})"
                )

            # Flux.1 Dev: also steer CLIP-L pooled vector_in.out_layer when pooled_output is available
            if arch_info.arch_id == ARCH_FLUX1_DEV:
                vec_patch = _build_flux1_vector_in_patch(
                    model_patcher=model,
                    dm=dm,
                    encoded_items=encoded_items,
                    contrastive_pairs=c_pairs,
                    debias_pairs=d_pairs,
                    debias_components=debias_components,
                    calibration_mode=calibration_mode,
                    strength_calibration=strength_calibration,
                    injection_mode=injection_mode,
                    gpu_device=gpu_device,
                    export_dtype=export_dtype,
                    log_fn=_log,
                )
                lora_dict.update(vec_patch)

        # 5. Live ComfyUI binding verification & detailed diagnostics
        bind = _verify_comfy_lora_binding(model, lora_dict)
        _log(
            f"ComfyUI Binding Check: matched={bind['matched_patches']} | "
            f"accepted={bind['accepted_by_patcher']} | keys={bind['accepted_keys']}"
        )
        if bind["rejected_keys"]:
            _log(f"WARNING: Rejected patch keys: {bind['rejected_keys']}")
        if bind["error"]:
            _log(f"Binding check error: {bind['error']}")
        if bind["accepted_by_patcher"] == 0:
            _log(
                "CRITICAL: ModelPatcher accepted 0 patches! Try switching injection_mode to 'rank1_pseudo_bias'."
            )

        total_bytes = sum(t.numel() * t.element_size() for t in lora_dict.values())
        elapsed = time.time() - t0
        consistency = stats.get("consistency", 0.0)
        quality_tag = "EXCELLENT" if consistency >= 0.70 else ("GOOD" if consistency >= 0.50 else "WEAK/NOISY")

        _log(
            f"Linearity: consistency={consistency:.3f} (min={stats.get('min_cos', 0.0):.3f}) [{quality_tag}] | "
            f"Debias: k={int(stats.get('debias_k', 0))}, residual={stats.get('residual_ratio', 1.0):.1%}"
        )
        _log(
            f"Scale ({calibration_mode}): norm_ref={stats.get('norm_ref', 0.0):.3f} | "
            f"raw_diff={stats.get('raw_norm', 0.0):.3f} ({stats.get('natural_ratio', 0.0):.1%} of ref) | "
            f"final_delta={stats.get('final_norm', 0.0):.3f} ({stats.get('final_ratio', 0.0):.1%} of ref) | "
            f"base_bias_norm={stats.get('base_bias_norm', 0.0):.3f}"
        )

        if arch_info.arch_id == ARCH_MINIMAX_H3:
            _log(
                f"MiniMax H3 mode='{minimax_h3_mode}': keep audio descriptions identical in contrastive pairs "
                "to avoid audio drift. Recommended test range: -1.5 .. +1.5."
            )
        elif arch_info.arch_id == ARCH_QWEN_IMAGE_21:
            _log("Qwen Image 2.1 note: steering targets txt_in.out_layer (avoids Dynamic VRAM drop on txt_in.text_norm).")

        _log(
            f"Done in {elapsed:.2f}s | Exported {len(lora_dict)} tensors "
            f"({total_bytes / 1024.0:.1f} KB, {save_dtype})."
        )

        # Guarantee the downstream KSampler reloads & repatches the model cleanly with the new LoRA
        _evict_model_from_vram(model, base_model)
        gc.collect()
        return (lora_dict, "\n".join(log_lines))