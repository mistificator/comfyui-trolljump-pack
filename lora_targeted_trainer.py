import gc
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.model_sampling
import comfy.utils

from .lora_trainer_core import (
    IMAGE_EXTENSIONS,
    RUNTIME,
    QuantSafeLoRALinear,
    SimpleAdafactor,
    StepProfiler,
    SwappedBlockWrapper,
    clone_if_inference,
    collect_linear_targets,
    compute_lora_spectral_metrics,
    de_inference_standard_tensors,
    disable_inference_mode,
    discover_dit_block_lists,
    ensure_comfy_kitchen_rope_autograd,
    estimate_block_dequant_cache_mb,
    format_lora_health_report,
    format_module_dump,
    index_lora_state_dict,
    is_quantized_linear,
    lookup_lora_entry,
    match_submodule_filter,
    move_module_base_only,
    parse_block_spec,
    patch_comfy_kitchen_rope,
    probe_block_vram_mb,
    verify_comfy_lora_binding,
)


# =============================================================================
# Auto-LR, Dataset Loading & Flow Matching Helpers
# =============================================================================

def compute_auto_learning_rate(
    num_trained_layers: int,
    full_model_ref_layers: int,
    start_step: int,
    steps: int,
    grad_accum: int,
    optimizer_name: str,
    lr_scheduler: str,
    is_resumed: bool,
) -> Tuple[float, str]:
    """
    Computes a burn-safe LoRA learning rate from layer coverage, total virtual step horizon
    (start_step + steps), grad_accum, scheduler, optimizer, and resume state.
    Leaves alpha/rank scaling intact so alpha < rank genuinely produces gentler updates.
    """
    base_lr = 7.0e-5

    # Gentle scaling when training a narrow subset of transformer blocks
    layer_ratio = float(max(1, full_model_ref_layers)) / float(max(1, num_trained_layers))
    layer_factor = min(1.80, max(0.80, layer_ratio ** 0.25))

    # Use total virtual horizon (floor=200) so short tests never spike LR
    horizon_steps = max(200, int(start_step) + int(steps))
    step_factor = min(1.20, max(0.55, (500.0 / float(horizon_steps)) ** 0.30))

    # Larger effective batch tolerates slightly higher LR
    accum_factor = min(1.80, float(max(1, grad_accum)) ** 0.30)

    # Cosine decay averages lower effective LR over the run
    sched_factor = 1.15 if lr_scheduler == "cosine" else 1.00

    # Smooth damping on resume/cascade runs when using constant_with_warmup
    resume_factor = 1.00
    if is_resumed:
        if lr_scheduler == "constant_with_warmup":
            eff_start = int(start_step) if start_step > 0 else 200
            resume_factor = min(0.85, max(0.35, 1.0 / math.sqrt(1.0 + float(eff_start) / 300.0)))
        elif start_step == 0:
            resume_factor = 0.70

    # Factored Adafactor uses RMS-normalized steps and needs higher nominal LR than AdamW
    opt_factor = 2.50 if optimizer_name == "Adafactor" else 1.00

    raw_lr = (
        base_lr
        * layer_factor
        * step_factor
        * accum_factor
        * sched_factor
        * resume_factor
        * opt_factor
    )
    max_cap = 6.0e-4 if optimizer_name == "Adafactor" else 2.0e-4
    min_cap = 2.0e-5 if optimizer_name == "Adafactor" else 1.5e-5
    final_lr = min(max_cap, max(min_cap, raw_lr))

    detail = (
        f"Auto-LR: {final_lr:.2e} "
        f"(layers={num_trained_layers}/{full_model_ref_layers} [{layer_factor:.2f}x], "
        f"horizon={horizon_steps} [{step_factor:.2f}x], accum={grad_accum} [{accum_factor:.2f}x], "
        f"sched={lr_scheduler} [{sched_factor:.2f}x], resume={'Y' if is_resumed else 'N'} [{resume_factor:.2f}x], "
        f"opt={optimizer_name} [{opt_factor:.2f}x])"
    )
    return final_lr, detail


def load_image_for_vae(path: str, target_res: int, flip: bool = False) -> torch.Tensor:
    """
    Loads an image, applies aspect-preserving resize + center crop to multiples of 32,
    and returns a ComfyUI VAE-compatible tensor of shape [1, H, W, 3] in [0.0, 1.0].
    """
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        if flip:
            img = ImageOps.mirror(img)

        w, h = img.size
        aspect = w / max(1, h)
        target_area = float(target_res * target_res)
        new_w = max(64, int(round(math.sqrt(target_area * aspect) / 32.0)) * 32)
        new_h = max(64, int(round(math.sqrt(target_area / aspect) / 32.0)) * 32)

        scale = max(new_w / w, new_h / h)
        resized_w = max(new_w, int(round(w * scale)))
        resized_h = max(new_h, int(round(h * scale)))
        img = img.resize((resized_w, resized_h), Image.Resampling.LANCZOS)

        left = (resized_w - new_w) // 2
        top = (resized_h - new_h) // 2
        img = img.crop((left, top, left + new_w, top + new_h))

        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)  # [1, H, W, 3]


def scan_dataset_folder(
    dataset_dir: str,
    default_caption: str,
    ignore_txt: bool = False,
) -> Tuple[List[Tuple[str, str]], int]:
    """
    Collects (image_path, caption_text) pairs from dataset_dir.
    If ignore_txt=True, skips sidecar .txt files and always uses default_caption.
    """
    if not dataset_dir or not os.path.isdir(dataset_dir):
        raise ValueError(f"Dataset directory does not exist: {dataset_dir}")

    items: List[Tuple[str, str]] = []
    txt_loaded = 0
    fallback_cap = default_caption.strip()

    for fname in sorted(os.listdir(dataset_dir)):
        ext = os.path.splitext(fname)[1].lower()
        if ext not in IMAGE_EXTENSIONS:
            continue
        img_path = os.path.join(dataset_dir, fname)
        caption = fallback_cap
        if not ignore_txt:
            txt_path = os.path.splitext(img_path)[0] + ".txt"
            if os.path.isfile(txt_path):
                try:
                    with open(txt_path, "r", encoding="utf-8") as f:
                        txt = f.read().strip()
                        if txt:
                            caption = txt
                            txt_loaded += 1
                except Exception:
                    pass
        items.append((img_path, caption))

    if not items:
        raise ValueError(f"No valid images found in dataset directory: {dataset_dir}")
    return items, txt_loaded


def _move_cond_value(val: Any, device: torch.device, compute_dtype: torch.dtype) -> Any:
    """Recursively moves tensors inside conditioning payloads to target device/dtype."""
    if isinstance(val, torch.Tensor):
        if val.is_floating_point():
            return val.to(device=device, dtype=compute_dtype)
        return val.to(device=device)
    if isinstance(val, list):
        return [_move_cond_value(x, device, compute_dtype) for x in val]
    if isinstance(val, tuple):
        return tuple(_move_cond_value(x, device, compute_dtype) for x in val)
    if isinstance(val, dict):
        return {k: _move_cond_value(v, device, compute_dtype) for k, v in val.items()}
    return val


def _prepare_apply_model_conds(
    base_model: Any,
    cached_cond: Tuple[torch.Tensor, Dict[str, Any]],
    noise_ref: torch.Tensor,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Converts cached CLIP output into kwargs accepted by ComfyUI's BaseModel.apply_model."""
    cond_tensor, cond_meta = cached_cond
    cond_dict: Dict[str, Any] = {
        "cross_attn": cond_tensor.to(device=device, dtype=compute_dtype),
        "noise": noise_ref,
    }
    if isinstance(cond_meta, dict):
        for k, v in cond_meta.items():
            if k in ("start_percent", "end_percent"):
                continue
            cond_dict[k] = _move_cond_value(v, device, compute_dtype)

    c_kwargs: Dict[str, Any] = {}
    cond_warn: Optional[str] = None
    if hasattr(base_model, "extra_conds"):
        try:
            processed = base_model.extra_conds(**cond_dict)
            for k, v in processed.items():
                if hasattr(v, "process_cond"):
                    try:
                        v = v.process_cond(batch_size=int(noise_ref.shape[0]), device=device)
                    except TypeError:
                        try:
                            v = v.process_cond(batch_size=int(noise_ref.shape[0]))
                        except Exception:
                            pass

                if hasattr(v, "concat") and hasattr(v, "cond"):
                    try:
                        val = v.concat([v.cond])
                    except Exception:
                        val = v.cond
                elif hasattr(v, "cond"):
                    val = v.cond
                else:
                    val = v

                if k == "c_crossattn" and isinstance(val, list) and len(val) == 1 and isinstance(val[0], torch.Tensor):
                    val = val[0]

                c_kwargs[k] = _move_cond_value(val, device, compute_dtype)
        except Exception as e:
            cond_warn = f"extra_conds() failed ({type(e).__name__}: {e}); falling back to raw c_crossattn."
            c_kwargs = {}

    if "c_crossattn" not in c_kwargs:
        c_kwargs["c_crossattn"] = cond_dict["cross_attn"]
    return c_kwargs, cond_warn


def _apply_flow_shift(u: torch.Tensor, timestep_shift: float) -> torch.Tensor:
    """Applies standard Flow Matching shift s*u / (1 + (s - 1)*u)."""
    if timestep_shift > 0.0 and abs(timestep_shift - 1.0) > 1e-4:
        return (timestep_shift * u) / (1.0 + (timestep_shift - 1.0) * u)
    return u


def _sample_flow_sigma_auto(
    batch_size: int,
    device: torch.device,
    timestep_shift: float,
    has_training_adapter: bool,
) -> torch.Tensor:
    """
    Automatic Flow Matching timestep sampling driven by training_adapter presence:
      - With training_adapter (de-distilled): uniform linear u in (0.02, 0.98) + shift
        (matches Krea 2 / Ostris official training recipe).
      - Without training_adapter (bare model/Turbo): logit-normal mapped into the safe band
        [0.08, 0.72] to avoid destructive high-noise (0.80..0.98) distillation breakdown.
    """
    if has_training_adapter:
        u = torch.rand((batch_size,), device=device, dtype=torch.float32) * 0.96 + 0.02
        return _apply_flow_shift(u, timestep_shift).clamp(0.02, 0.98)

    # Safe mid-noise band for bare Turbo / non-adapter runs
    u = torch.sigmoid(torch.randn((batch_size,), device=device, dtype=torch.float32))
    s = _apply_flow_shift(u, timestep_shift)
    return (0.08 + 0.64 * s).clamp(0.08, 0.72)


# =============================================================================
# Main ComfyUI Node: Trolljump Targeted LoRA Trainer
# =============================================================================

class LoRA_Targeted_Trainer:
    DESCRIPTION = (
        "Targeted low-VRAM LoRA trainer for DiT models (Krea 2, ZIT, FLUX), including 4-bit/8-bit quantized checkpoints.\n"
        "Trains only the selected transformer block window while skipping gradients for earlier blocks.\n\n"
        "Quick Parameter Guide:\n"
        "- training_adapter (optional): Connect a de-distillation adapter (e.g. krea2_turbo_training_adapter_v1.safetensors via Trolljump LoRA Loader). "
        "Applied frozen on the fly (never saved into output LoRA) and automatically selects linear shifted timesteps; without it, uses a safe [0.08..0.72] band.\n"
        "- target_blocks: Block indices/ranges to train ('10-16' for Krea 2 faces, '19-24' for ZIT faces, or 'all').\n"
        "- ignore_txt_captions: Enable to ignore .txt booru tags and train all images on default_caption.\n"
        "- start_step & end_step: Virtual step counter for cascading multiple trainer nodes (lora -> resume_lora, end_step -> start_step).\n"
        "- max_spectral_stop: Burn protection (default 2.0; 0.0 = off). Stops cleanly when peak spectral norm hits threshold.\n"
        "- learning_rate: 0.0 = burn-safe Auto-LR from layer share, total horizon (start_step + steps), accum & resume state. Set >0 for manual LR.\n"
        "- loss_type: huber (recommended, suppresses outlier spikes) or mse (classic L2).\n"
        "- grad_accum: Virtual batch size (averages N images per step at 0 extra VRAM).\n"
        "- timestep_shift: Flow Matching noise shift (2.0 default; 1.5-2.0 for faces/identity, 2.5-3.0 for coarse structure)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Base diffusion model (supports bf16, fp8, nvfp4, mxfp8, 4-bit)."}),
                "clip": ("CLIP", {"tooltip": "Text encoder used once in Phase 1 to cache captions to CPU RAM, then unloaded."}),
                "vae": ("VAE", {"tooltip": "VAE used once in Phase 1 to cache image latents to CPU RAM, then unloaded."}),
                "dataset_dir": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Folder with training images (.png/.jpg/.webp). Optional matching .txt files override default_caption unless ignore_txt_captions is On.",
                    },
                ),
                "default_caption": (
                    "STRING",
                    {
                        "default": "portrait photo of ohwx woman",
                        "multiline": False,
                        "tooltip": "Caption used for images without a sidecar .txt file (or for ALL images when ignore_txt_captions is On).",
                    },
                ),
                "ignore_txt_captions": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "On (Use default_caption only)",
                        "label_off": "Off (Load .txt captions)",
                        "tooltip": "Ignores sidecar .txt files (e.g. dense booru tags) and trains every image with default_caption.",
                    },
                ),
                "target_blocks": (
                    "STRING",
                    {
                        "default": "10-16",
                        "multiline": False,
                        "tooltip": "Transformer blocks to train: e.g. '10-16' (Krea 2 face core), '19-24' (ZIT face), or 'all'. Earlier blocks run in no_grad.",
                    },
                ),
                "target_submodules": (
                    ["attn + mlp (no mod)", "all_linear", "attn_only", "mlp_only"],
                    {
                        "default": "attn + mlp (no mod)",
                        "tooltip": "Which linear projections inside target_blocks receive LoRA. Excluding mod/AdaLN keeps color/contrast clean.",
                    },
                ),
                "rank": (
                    "INT",
                    {
                        "default": 32,
                        "min": 4,
                        "max": 128,
                        "step": 4,
                        "tooltip": "LoRA rank (capacity). r=32 on a 6-7 block window gives high facial fidelity in a compact file.",
                    },
                ),
                "alpha": (
                    "FLOAT",
                    {
                        "default": 16.0,
                        "min": 1.0,
                        "max": 128.0,
                        "step": 1.0,
                        "tooltip": "LoRA scaling numerator (scale = alpha / rank). Default 16 with rank 32 (0.5x) gives smoother, burn-resistant convergence.",
                    },
                ),
                "start_step": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 1000000,
                        "step": 1,
                        "tooltip": "Virtual starting step index (0 for fresh run). Connect previous trainer's end_step here to cascade nodes cleanly.",
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 500,
                        "min": 10,
                        "max": 20000,
                        "step": 10,
                        "tooltip": "Maximum optimizer steps to run in THIS node (may stop early if max_spectral_stop triggers).",
                    },
                ),
                "max_spectral_stop": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.1,
                        "round": 0.1,
                        "tooltip": "Burn protection: stops training early once peak LoRA spectral norm reaches this value (0.0 = disabled; 1.8-2.2 recommended).",
                    },
                ),
                "learning_rate": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1e-2,
                        "step": 1e-5,
                        "round": False,
                        "tooltip": "0.0 = burn-safe Auto-LR (calculated from trained layer share, total horizon start_step+steps, accum & resume state). Set >0 for manual LR.",
                    },
                ),
                "lr_scheduler": (
                    ["cosine", "constant_with_warmup", "inverse_sqrt"],
                    {
                        "default": "cosine",
                        "tooltip": "cosine = smooth decay to 10% over global steps (recommended); constant_with_warmup = steady LR; inverse_sqrt = schedule-free decay for cascading.",
                    },
                ),
                "loss_type": (
                    ["huber", "mse"],
                    {
                        "default": "huber",
                        "tooltip": "huber = matches MSE for normal errors while capping outlier gradient spikes (recommended); mse = standard L2 loss.",
                    },
                ),
                "optimizer": (
                    ["AdamW", "Adafactor", "AdamW8bit"],
                    {
                        "default": "AdamW",
                        "tooltip": "AdamW = most accurate (small footprint on 6-7 blocks); Adafactor = lowest VRAM, no extra deps; AdamW8bit = requires bitsandbytes.",
                    },
                ),
                "resolution": (
                    [512, 768, 1024, 1280, 1536],
                    {
                        "default": 1024,
                        "tooltip": "Target aspect-preserving pixel area (multiples of 32). Krea 2 native training sizes are 512 (fast tests) and 1024 (final quality).",
                    },
                ),
                "grad_accum": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 16,
                        "step": 1,
                        "tooltip": "Gradient accumulation (virtual batch size). Averages N images before each update at 0 extra VRAM; each step takes N times longer.",
                    },
                ),
                "timestep_shift": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 0.5,
                        "max": 6.0,
                        "step": 0.1,
                        "tooltip": "Flow Matching noise shift. Timestep distribution auto-adapts: linear shifted when training_adapter is connected, safe [0.08..0.72] band without it.",
                    },
                ),
                "offload_mode": (
                    ["auto_block_swap", "aggressive_block_swap", "none"],
                    {
                        "default": "auto_block_swap",
                        "tooltip": "auto_block_swap = keep trained window on GPU, zero-copy swap rest; aggressive = swap trained base weights too (~3GB VRAM); none = all on GPU.",
                    },
                ),
                "use_vram_cache": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "On (Dequant + GPU Cache)",
                        "label_off": "Off (Strict Low VRAM)",
                        "tooltip": "Uses free VRAM headroom for per-block dequantization cache (2x fewer 4-bit unpacks) and extra GPU-resident blocks. Turn Off for strict ~4GB VRAM.",
                    },
                ),
                "flip_augment": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Doubles dataset with horizontal flips. Enable for general faces/styles; keep Off if subject has asymmetric marks/text.",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": 0,
                        "max": 0xFFFFFFFF,
                        "tooltip": "Base random seed. Combined with start_step during training so cascaded nodes never repeat identical noise or sample order.",
                    },
                ),
                "save_dtype": (
                    ["bf16", "fp16", "fp32"],
                    {
                        "default": "bf16",
                        "tooltip": "Export precision of the output LORA_MODEL dictionary.",
                    },
                ),
            },
            "optional": {
                "training_adapter": (
                    "LORA_MODEL",
                    {
                        "tooltip": "Optional frozen de-distillation training adapter (e.g. krea2_turbo_training_adapter_v1.safetensors via Trolljump LoRA Loader). Never leaked into output LoRA.",
                    },
                ),
                "resume_lora": (
                    "LORA_MODEL",
                    {
                        "tooltip": "Optional existing LORA_MODEL with matching target_blocks & rank to continue training from (connect previous trainer's lora output).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("LORA_MODEL", "STRING", "INT")
    RETURN_NAMES = ("lora", "log", "end_step")
    FUNCTION = "train"
    CATEGORY = "advanced/training/Trolljump"

    @disable_inference_mode
    def train(
        self,
        model,
        clip,
        vae,
        dataset_dir: str,
        default_caption: str,
        ignore_txt_captions: bool,
        target_blocks: str,
        target_submodules: str,
        rank: int,
        alpha: float,
        start_step: int,
        steps: int,
        max_spectral_stop: float,
        learning_rate: float,
        lr_scheduler: str,
        loss_type: str,
        optimizer: str,
        resolution: int,
        grad_accum: int,
        timestep_shift: float,
        offload_mode: str,
        use_vram_cache: bool,
        flip_augment: bool,
        seed: int,
        save_dtype: str,
        training_adapter: Optional[Dict[str, torch.Tensor]] = None,
        resume_lora: Optional[Dict[str, torch.Tensor]] = None,
    ):
        t_start = time.time()
        log_lines: List[str] = []

        def _log(msg: str):
            for line in msg.splitlines():
                print(f"[Trolljump Trainer] {line}")
                log_lines.append(line)

        start_step = max(0, int(start_step))
        steps = max(1, int(steps))
        planned_end_step = start_step + steps
        actual_end_step = start_step
        max_spectral_stop = max(0.0, float(max_spectral_stop))
        RUNTIME.reset()

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        gpu_device = mm.get_torch_device()
        cpu_device = torch.device("cpu")
        offload_device = getattr(model, "offload_device", cpu_device)
        compute_dtype = torch.bfloat16 if (
            gpu_device.type == "cuda" and torch.cuda.is_bf16_supported()
        ) else torch.float16

        # ---------------------------------------------------------------------
        # Phase 0: Scan Dataset
        # ---------------------------------------------------------------------
        dataset_items, txt_loaded_count = scan_dataset_folder(
            dataset_dir,
            default_caption,
            ignore_txt=ignore_txt_captions,
        )
        cap_mode_str = (
            "default_caption ONLY (.txt ignored)"
            if ignore_txt_captions
            else f".txt loaded for {txt_loaded_count}/{len(dataset_items)} images"
        )
        _log(
            f"Dataset: {len(dataset_items)} images from '{dataset_dir}' | "
            f"Res: {resolution} | Flip: {flip_augment} | Captions: {cap_mode_str}"
        )

        # ---------------------------------------------------------------------
        # Phase 1: Cache Latents (VAE) & Text Embeddings (CLIP) to CPU RAM
        # ---------------------------------------------------------------------
        _log("Phase 1/3: Caching VAE latents and CLIP embeddings to CPU RAM...")
        mm.unload_all_models()
        gc.collect()
        if gpu_device.type == "cuda":
            torch.cuda.empty_cache()

        latent_format = getattr(model.model, "latent_format", None)
        cached_samples: List[Dict[str, Any]] = []
        caption_cache: Dict[str, Tuple[torch.Tensor, Dict[str, Any]]] = {}

        # 1A: Encode images with VAE
        with torch.no_grad():
            for img_path, caption in dataset_items:
                mm.throw_exception_if_processing_interrupted()
                for do_flip in ([False, True] if flip_augment else [False]):
                    px = load_image_for_vae(img_path, resolution, flip=do_flip)
                    lat = vae.encode(px[:, :, :, :3])
                    if latent_format is not None and hasattr(latent_format, "process_in"):
                        lat = latent_format.process_in(lat)
                    cached_samples.append({
                        "latent": clone_if_inference(lat.detach().to(device=cpu_device, dtype=torch.bfloat16)),
                        "caption": caption,
                        "name": os.path.basename(img_path) + ("_flip" if do_flip else ""),
                    })
                    del px, lat

        mm.unload_all_models()
        gc.collect()
        if gpu_device.type == "cuda":
            torch.cuda.empty_cache()

        # 1B: Encode unique captions with CLIP
        unique_captions = sorted({s["caption"] for s in cached_samples})
        with torch.no_grad():
            for cap in unique_captions:
                mm.throw_exception_if_processing_interrupted()
                tokens = clip.tokenize(cap)
                cond_list = clip.encode_from_tokens_scheduled(tokens)
                c_tensor, c_meta = cond_list[0][0], cond_list[0][1]
                cpu_meta = (
                    clone_if_inference(_move_cond_value(c_meta, cpu_device, torch.bfloat16))
                    if isinstance(c_meta, dict)
                    else {}
                )
                caption_cache[cap] = (
                    clone_if_inference(c_tensor.detach().to(device=cpu_device, dtype=torch.bfloat16)),
                    cpu_meta,
                )
                del tokens, cond_list

        mm.unload_all_models()
        gc.collect()
        if gpu_device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(gpu_device)

        lat0 = cached_samples[0]["latent"].float()
        cap0 = cached_samples[0]["caption"]
        cap0_preview = (cap0[:110] + "...") if len(cap0) > 110 else cap0
        cond0_t, cond0_meta = caption_cache[cap0]
        _log(
            f"Cached {len(cached_samples)} latents (sample0 shape={tuple(lat0.shape)}, "
            f"mean={lat0.mean().item():+.3f}, std={lat0.std().item():.3f}) "
            f"and {len(unique_captions)} unique caption(s) in CPU RAM."
        )
        _log(
            f"Sample0 caption: '{cap0_preview}' | cond={tuple(cond0_t.shape)}, meta_keys={sorted(cond0_meta.keys())}"
        )
        del lat0

        # ---------------------------------------------------------------------
        # Phase 2: Inspect Architecture, Attach Training Adapter, Inject LoRA & Block Swap
        # ---------------------------------------------------------------------
        base_model = model.model
        diffusion_model = base_model.diffusion_model

        try:
            model.unpatch_model(device_to=cpu_device, unpatch_weights=True)
        except Exception:
            try:
                model.unpatch_model(cpu_device)
            except Exception:
                pass

        block_lists = discover_dit_block_lists(diffusion_model)
        if not block_lists:
            raise RuntimeError("Could not auto-detect DiT transformer block ModuleList inside diffusion_model.")

        primary_list_name, primary_blocks = block_lists[0]
        total_blocks = len(primary_blocks)
        train_block_indices = parse_block_spec(target_blocks, total_blocks)
        if not train_block_indices:
            raise ValueError(f"No valid block indices parsed from target_blocks='{target_blocks}' (total={total_blocks}).")

        min_train_idx = min(train_block_indices)
        _log(
            f"Detected '{primary_list_name}' ({total_blocks} blocks). "
            f"Training blocks: {sorted(train_block_indices)} | Filter: {target_submodules}"
        )

        # Count reference full-model non-mod linear layers for Auto-LR scaling
        sample_targets_per_block = sum(
            1 for _, _, sn, _ in collect_linear_targets(primary_blocks[min_train_idx])
            if match_submodule_filter(sn, "attn + mlp (no mod)")
        )
        full_model_ref_layers = max(1, sample_targets_per_block * total_blocks)

        adapter_index = index_lora_state_dict(training_adapter)
        resume_index = index_lora_state_dict(resume_lora)

        replaced_linears: List[Tuple[nn.Module, str, nn.Module]] = []
        original_blocks: List[nn.Module] = list(primary_blocks)
        lora_wrappers: List[QuantSafeLoRALinear] = []
        rope_restores: List[Tuple[Any, str, Any]] = []
        resumed_count = 0
        adapter_attached_prefix = 0
        adapter_attached_grad = 0
        adapter_attached_other = 0

        # Freeze all base parameters explicitly
        orig_requires_grad: Dict[int, bool] = {}
        for p in diffusion_model.parameters():
            orig_requires_grad[id(p)] = p.requires_grad
            if p.requires_grad:
                p.requires_grad_(False)

        model_sampling = base_model.model_sampling
        sigma_min_val = float(getattr(model_sampling, "sigma_min", 0.03))
        sigma_max_val = float(getattr(model_sampling, "sigma_max", 14.6))
        is_flow_const = (
            isinstance(model_sampling, comfy.model_sampling.CONST)
            or sigma_max_val <= 1.05
        )
        orig_calc_denoised = model_sampling.calculate_denoised
        orig_in_training = getattr(mm, "in_training", False)
        captured_output: Dict[str, Optional[torch.Tensor]] = {"v": None}

        def _hooked_calc_denoised(sigma, model_output, model_input):
            captured_output["v"] = model_output
            return orig_calc_denoised(sigma, model_output, model_input)

        profiler = StepProfiler(gpu_device)
        lora_state_dict: Dict[str, torch.Tensor] = {}
        early_stopped = False

        try:
            # 2A-prefix: If training_adapter is provided, wrap ONLY matching linear layers in prefix blocks 0..min_train_idx-1
            if adapter_index["total_pairs"] > 0:
                for b_idx in range(0, min_train_idx):
                    block = primary_blocks[b_idx]
                    block_prefix = f"diffusion_model.{primary_list_name}.{b_idx}"
                    for parent_mod, leaf_name, sub_name, orig_lin in collect_linear_targets(block):
                        full_key = f"{block_prefix}.{sub_name}"
                        ad_entry = lookup_lora_entry(adapter_index, full_key)
                        if ad_entry is None:
                            continue
                        wrapper = QuantSafeLoRALinear(
                            base_module=orig_lin,
                            full_key=full_key,
                            compute_dtype=compute_dtype,
                            trainable=False,
                        )
                        if wrapper.attach_frozen_adapter(
                            clone_if_inference(ad_entry["down"]),
                            clone_if_inference(ad_entry["up"]),
                            src_alpha=ad_entry.get("alpha"),
                            strength=1.0,
                        ):
                            setattr(parent_mod, leaf_name, wrapper)
                            replaced_linears.append((parent_mod, leaf_name, orig_lin))
                            adapter_attached_prefix += 1

            # 2A-grad: Wrap all linear layers in blocks [min_train_idx .. total_blocks - 1]
            matched_class_names: Set[str] = set()
            for b_idx in range(min_train_idx, total_blocks):
                block = primary_blocks[b_idx]
                is_train_block = b_idx in train_block_indices
                block_prefix = f"diffusion_model.{primary_list_name}.{b_idx}"

                for parent_mod, leaf_name, sub_name, orig_lin in collect_linear_targets(block):
                    full_key = f"{block_prefix}.{sub_name}"
                    enable_lora = is_train_block and match_submodule_filter(sub_name, target_submodules)
                    wrapper = QuantSafeLoRALinear(
                        base_module=orig_lin,
                        full_key=full_key,
                        compute_dtype=compute_dtype,
                        trainable=enable_lora,
                        rank=rank,
                        alpha=alpha,
                        dropout=0.0,
                        lora_device=gpu_device,
                    )

                    # Attach optional frozen de-distillation training adapter on this layer
                    if adapter_index["total_pairs"] > 0:
                        ad_entry = lookup_lora_entry(adapter_index, full_key)
                        if ad_entry is not None:
                            if wrapper.attach_frozen_adapter(
                                clone_if_inference(ad_entry["down"]),
                                clone_if_inference(ad_entry["up"]),
                                src_alpha=ad_entry.get("alpha"),
                                strength=1.0,
                            ):
                                adapter_attached_grad += 1

                    # Load optional resume_lora weights
                    if enable_lora and resume_index["total_pairs"] > 0:
                        rp = lookup_lora_entry(resume_index, full_key)
                        if rp is not None:
                            if wrapper.load_from_state_dict_pair(
                                clone_if_inference(rp["down"]),
                                clone_if_inference(rp["up"]),
                                src_alpha=rp.get("alpha"),
                            ):
                                resumed_count += 1

                    setattr(parent_mod, leaf_name, wrapper)
                    replaced_linears.append((parent_mod, leaf_name, orig_lin))
                    if enable_lora:
                        lora_wrappers.append(wrapper)
                        matched_class_names.add(type(orig_lin).__name__)

            if not lora_wrappers:
                dump_str = format_module_dump(primary_blocks[min_train_idx], limit=40)
                _log(f"Block[{min_train_idx}] module dump:\n{dump_str}")
                raise RuntimeError(
                    f"No trainable Linear layers matched target_blocks='{target_blocks}' & "
                    f"target_submodules='{target_submodules}'. Check console for Block[{min_train_idx}] module dump."
                )

            # 2B: Wrap non-block modules for output-head quant bridges and/or matching training_adapter keys
            head_wrapped = 0
            for child_name, child_mod in diffusion_model.named_children():
                if child_name == primary_list_name:
                    continue
                is_head = any(tok in child_name.lower() for tok in ("final", "last", "out", "head", "unpatch"))
                for parent_mod, leaf_name, sub_name, orig_lin in collect_linear_targets(child_mod):
                    full_key = f"diffusion_model.{child_name}.{sub_name}"
                    ad_entry = lookup_lora_entry(adapter_index, full_key) if adapter_index["total_pairs"] > 0 else None
                    need_quant_bridge = is_head and is_quantized_linear(orig_lin)
                    if not need_quant_bridge and ad_entry is None:
                        continue

                    wrapper = QuantSafeLoRALinear(
                        base_module=orig_lin,
                        full_key=full_key,
                        compute_dtype=compute_dtype,
                        trainable=False,
                    )
                    attached_ok = False
                    if ad_entry is not None:
                        attached_ok = wrapper.attach_frozen_adapter(
                            clone_if_inference(ad_entry["down"]),
                            clone_if_inference(ad_entry["up"]),
                            src_alpha=ad_entry.get("alpha"),
                            strength=1.0,
                        )
                        if attached_ok:
                            adapter_attached_other += 1

                    if need_quant_bridge or attached_ok:
                        setattr(parent_mod, leaf_name, wrapper)
                        replaced_linears.append((parent_mod, leaf_name, orig_lin))
                        if need_quant_bridge:
                            head_wrapped += 1

            total_adapter_attached = adapter_attached_prefix + adapter_attached_grad + adapter_attached_other
            has_active_adapter = total_adapter_attached > 0

            if adapter_index["total_pairs"] > 0:
                if has_active_adapter:
                    _log(
                        f"Training adapter ACTIVE: attached {total_adapter_attached}/{adapter_index['total_pairs']} layers "
                        f"(prefix={adapter_attached_prefix}, grad_zone={adapter_attached_grad}, other={adapter_attached_other})"
                    )
                else:
                    _log(
                        f"WARNING: training_adapter provided ({adapter_index['total_pairs']} pairs, "
                        f"samples={adapter_index['sample_keys']}) but 0 layers matched this model!"
                    )

            total_lora_params = sum(w.lora_down.numel() + w.lora_up.numel() for w in lora_wrappers)
            _log(
                f"Matched classes: {sorted(matched_class_names)} | Injected {len(lora_wrappers)} trainable LoRA layers "
                f"({total_lora_params / 1e6:.2f}M params, r={rank}, alpha={alpha})"
                + (f" | Head quant bridges: {head_wrapped}" if head_wrapped > 0 else "")
                + (f" | Resumed: {resumed_count}" if resumed_count > 0 else "")
            )

            # 2C: Sanitize any inference-mode standard tensors and move non-block modules to GPU
            de_inf_cnt = de_inference_standard_tensors(diffusion_model)
            if de_inf_cnt > 0:
                _log(f"Converted {de_inf_cnt} inference-mode base tensors to regular tensors.")

            for child_name, child_mod in diffusion_model.named_children():
                if child_name == primary_list_name:
                    continue
                child_mod.to(device=gpu_device)

            for p_name, p in list(diffusion_model._parameters.items()):
                if p is not None and p.device != gpu_device:
                    diffusion_model._parameters[p_name] = nn.Parameter(
                        p.detach().to(device=gpu_device),
                        requires_grad=p.requires_grad,
                    )
            for b_name, b in list(diffusion_model._buffers.items()):
                if b is not None and b.device != gpu_device:
                    diffusion_model._buffers[b_name] = b.to(device=gpu_device)

            # 2D: Place blocks on baseline devices, then allocate VRAM cache (per-block dequant + GPU residency)
            swap_flags: Dict[int, bool] = {}
            roles: Dict[int, str] = {}
            for b_idx in range(total_blocks):
                if b_idx < min_train_idx:
                    roles[b_idx] = "prefix"
                    swap_flags[b_idx] = offload_mode in ("auto_block_swap", "aggressive_block_swap")
                elif b_idx in train_block_indices:
                    roles[b_idx] = "train"
                    swap_flags[b_idx] = (offload_mode == "aggressive_block_swap")
                else:
                    roles[b_idx] = "tail"
                    swap_flags[b_idx] = offload_mode in ("auto_block_swap", "aggressive_block_swap")

                move_module_base_only(primary_blocks[b_idx], cpu_device if swap_flags[b_idx] else gpu_device)

            enable_dequant_cache = False
            if use_vram_cache and gpu_device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.synchronize(gpu_device)
                free_now_bytes, total_vram_bytes = torch.cuda.mem_get_info(gpu_device)
                free_now_mb = free_now_bytes / (1024.0 * 1024.0)
                total_vram_mb = total_vram_bytes / (1024.0 * 1024.0)

                bytes_per_param = 16.0 if optimizer == "AdamW" else 8.0
                opt_mb = (total_lora_params * bytes_per_param) / (1024.0 * 1024.0)
                act_mb = {
                    512: 750.0,
                    768: 1200.0,
                    1024: 1850.0,
                    1280: 2750.0,
                    1536: 3900.0,
                }.get(int(resolution), 1850.0)
                safety_reserve_mb = max(1400.0, 0.16 * total_vram_mb)

                tail_candidates = [i for i in range(min_train_idx, total_blocks) if swap_flags[i]]
                prefix_candidates = [i for i in range(min_train_idx - 1, -1, -1) if swap_flags[i]]
                all_candidates = tail_candidates + prefix_candidates

                block_mb = (
                    probe_block_vram_mb(primary_blocks[all_candidates[0]], gpu_device, cpu_device)
                    if all_candidates
                    else 0.0
                )
                one_swap_reserve = block_mb * 1.15 if all_candidates else 0.0
                headroom_mb = free_now_mb - opt_mb - act_mb - safety_reserve_mb - one_swap_reserve

                # Priority 1: Reserve per-block dequantization cache (halves 4-bit unpacks in backward)
                dequant_block_mb = estimate_block_dequant_cache_mb(primary_blocks[min_train_idx], compute_dtype)
                dequant_reserve_mb = dequant_block_mb * 1.15
                if dequant_block_mb > 0.0 and headroom_mb >= dequant_reserve_mb:
                    enable_dequant_cache = True
                    headroom_mb -= dequant_reserve_mb

                # Priority 2 (auto_block_swap only): Promote tail (2x visited) then prefix blocks to GPU
                kept_tail = 0
                kept_prefix = 0
                if offload_mode == "auto_block_swap" and all_candidates and block_mb > 0.0:
                    spent_mb = 0.0
                    for b_idx in all_candidates:
                        if spent_mb + block_mb <= headroom_mb:
                            swap_flags[b_idx] = False
                            move_module_base_only(primary_blocks[b_idx], gpu_device)
                            spent_mb += block_mb
                            if b_idx >= min_train_idx:
                                kept_tail += 1
                            else:
                                kept_prefix += 1

                _log(
                    f"VRAM cache ON: dequant_cache={'ON' if enable_dequant_cache else 'OFF (low headroom)'} "
                    f"(~{dequant_block_mb:.0f}MB/block) | "
                    f"GPU-resident extra blocks: {kept_tail}/{len(tail_candidates)} tail, "
                    f"{kept_prefix}/{len(prefix_candidates)} prefix "
                    f"(block~{block_mb:.0f}MB, freeNow={free_now_mb:.0f}MB, reserve={safety_reserve_mb:.0f}MB)"
                )
            elif not use_vram_cache:
                _log("VRAM cache OFF: strict low-VRAM mode (no per-block dequant cache, no extra GPU block promotion).")

            # Wrap each block in SwappedBlockWrapper
            for b_idx in range(total_blocks):
                primary_blocks[b_idx] = SwappedBlockWrapper(
                    block=primary_blocks[b_idx],
                    block_idx=b_idx,
                    role=roles[b_idx],
                    is_first_grad_block=(b_idx == min_train_idx),
                    swap_to_cpu=swap_flags[b_idx],
                    enable_dequant_cache=enable_dequant_cache,
                    gpu_device=gpu_device,
                    cpu_device=cpu_device,
                )

            # 2E: Activate differentiable RoPE bridges for comfy_kitchen
            ck_reg = ensure_comfy_kitchen_rope_autograd()
            rope_restores = patch_comfy_kitchen_rope()
            if ck_reg > 0 or rope_restores:
                _log(f"RoPE autograd bridge active (ops_registered={ck_reg}, patched_refs={len(rope_restores)}).")

            # -----------------------------------------------------------------
            # Phase 3: Training Loop
            # -----------------------------------------------------------------
            trainable_params = []
            for w in lora_wrappers:
                trainable_params.append(w.lora_down)
                trainable_params.append(w.lora_up)

            is_resumed_run = (start_step > 0) or (resumed_count > 0)

            if learning_rate <= 0.0:
                effective_lr, auto_lr_desc = compute_auto_learning_rate(
                    num_trained_layers=len(lora_wrappers),
                    full_model_ref_layers=full_model_ref_layers,
                    start_step=start_step,
                    steps=steps,
                    grad_accum=grad_accum,
                    optimizer_name=optimizer,
                    lr_scheduler=lr_scheduler,
                    is_resumed=is_resumed_run,
                )
                _log(auto_lr_desc)
            else:
                effective_lr = float(learning_rate)

            opt_name_used = optimizer
            if optimizer == "AdamW8bit":
                try:
                    import bitsandbytes as bnb
                    opt = bnb.optim.AdamW8bit(trainable_params, lr=effective_lr, weight_decay=0.01)
                except Exception as e:
                    _log(f"bitsandbytes unavailable ({e}), falling back to PyTorch AdamW.")
                    opt_name_used = "AdamW (fallback)"
                    opt = torch.optim.AdamW(trainable_params, lr=effective_lr, weight_decay=0.01)
            elif optimizer == "Adafactor":
                opt = SimpleAdafactor(trainable_params, lr=effective_lr, weight_decay=0.01)
            else:
                opt = torch.optim.AdamW(trainable_params, lr=effective_lr, weight_decay=0.01)

            warmup_steps = max(5, min(50, int(planned_end_step * 0.05)))
            resume_stabilize_steps = min(5, max(1, steps // 10)) if is_resumed_run else 0

            def _lr_lambda(cur_local_step: int) -> float:
                g_step = start_step + cur_local_step

                if lr_scheduler == "inverse_sqrt":
                    inv_warm = 20
                    if g_step < inv_warm:
                        base_mult = float(g_step + 1) / float(inv_warm)
                    else:
                        base_mult = max(0.1, 1.0 / math.sqrt(1.0 + float(g_step - inv_warm) / 200.0))
                elif lr_scheduler == "cosine":
                    if g_step < warmup_steps:
                        base_mult = float(g_step + 1) / float(max(1, warmup_steps))
                    else:
                        progress = float(g_step - warmup_steps) / float(max(1, planned_end_step - warmup_steps))
                        base_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
                else:
                    if g_step < warmup_steps:
                        base_mult = float(g_step + 1) / float(max(1, warmup_steps))
                    else:
                        base_mult = 1.0

                if resume_stabilize_steps > 0 and cur_local_step < resume_stabilize_steps:
                    ramp = float(cur_local_step + 1) / float(resume_stabilize_steps)
                    return base_mult * ramp
                return base_mult

            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

            loop_seed = (seed + start_step * 1000003) & 0xFFFFFFFF
            torch.manual_seed(loop_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(loop_seed)

            if hasattr(mm, "in_training"):
                mm.in_training = True
            model_sampling.calculate_denoised = _hooked_calc_denoised
            diffusion_model.train(False)
            for w in lora_wrappers:
                w.train(True)

            auto_ts_desc = (
                "auto:linear[0.02..0.98] (training_adapter active)"
                if has_active_adapter
                else "auto:safe_band[0.08..0.72] (no training_adapter)"
            )
            stop_str = f"spec<={max_spectral_stop:.2f}" if max_spectral_stop > 0.0 else "off"
            _log(
                f"Phase 3/3: Training {steps} steps (virtual {start_step + 1}..{planned_end_step}) | "
                f"Sampling: {type(model_sampling).__name__} ({auto_ts_desc}, shift={timestep_shift:.1f}) | "
                f"Loss: {loss_type} | Opt: {opt_name_used} | LR: {effective_lr:.2e} ({lr_scheduler}) | "
                f"Accum: {grad_accum} | AutoStop: {stop_str} | Offload: {offload_mode}"
            )

            pbar = comfy.utils.ProgressBar(steps)
            ema_loss: Optional[float] = None
            num_samples = len(cached_samples)
            cur_epoch_idx = -1
            cur_epoch_order: List[int] = []
            warned_cond_once = False

            log_interval = max(1, min(25, steps // 10))
            spec_check_interval = min(log_interval, 10) if max_spectral_stop > 0.0 else log_interval
            last_spec_stats: Tuple[float, float, float, str] = (0.0, 0.0, 0.0, "")

            opt.zero_grad(set_to_none=True)
            RUNTIME.profiler = profiler
            t_loop_start = time.time()

            for local_step in range(1, steps + 1):
                mm.throw_exception_if_processing_interrupted()
                global_step = start_step + local_step

                profile_this_step = (local_step <= 2)
                profiler.begin_step(profile_this_step)
                t_step_wall = profiler.start() if profile_this_step else 0.0

                step_loss_val = 0.0
                last_sigma_val = 0.0

                for accum_i in range(grad_accum):
                    run_integrity = (local_step == 1 and accum_i == 0)
                    if run_integrity:
                        RUNTIME.integrity_check = {
                            "dequant_errs": [],
                            "recompute_errs": [],
                            "inplace_blocks": [],
                        }
                    else:
                        RUNTIME.integrity_check = None

                    t_prep = profiler.start()
                    micro_idx = (global_step - 1) * grad_accum + accum_i
                    epoch_idx = micro_idx // num_samples
                    pos_in_epoch = micro_idx % num_samples
                    if epoch_idx != cur_epoch_idx:
                        cur_epoch_idx = epoch_idx
                        cur_epoch_order = list(range(num_samples))
                        epoch_rng = random.Random((seed ^ ((epoch_idx + 1) * 0x9E3779B1)) & 0xFFFFFFFF)
                        epoch_rng.shuffle(cur_epoch_order)
                    sample = cached_samples[cur_epoch_order[pos_in_epoch]]

                    x0 = sample["latent"].to(device=gpu_device, dtype=torch.float32)
                    noise = torch.randn_like(x0)

                    if is_flow_const:
                        sigma = _sample_flow_sigma_auto(
                            x0.shape[0],
                            gpu_device,
                            timestep_shift,
                            has_training_adapter=has_active_adapter,
                        )
                    else:
                        u = torch.rand((x0.shape[0],), device=gpu_device, dtype=torch.float32)
                        sigma = torch.exp(
                            math.log(max(1e-4, sigma_min_val))
                            + u * (math.log(max(1e-3, sigma_max_val)) - math.log(max(1e-4, sigma_min_val)))
                        )
                    last_sigma_val = float(sigma.mean().item())

                    if hasattr(model_sampling, "noise_scaling"):
                        x_t_f32 = model_sampling.noise_scaling(sigma, noise, x0)
                    elif is_flow_const:
                        sv = sigma.view(-1, *([1] * (x0.ndim - 1)))
                        x_t_f32 = (1.0 - sv) * x0 + sv * noise
                    else:
                        sv = sigma.view(-1, *([1] * (x0.ndim - 1)))
                        x_t_f32 = x0 + sv * noise

                    x_t_in = x_t_f32.to(dtype=compute_dtype)
                    c_kwargs, cond_warn = _prepare_apply_model_conds(
                        base_model,
                        caption_cache[sample["caption"]],
                        x_t_in,
                        gpu_device,
                        compute_dtype,
                    )
                    profiler.stop("prep", t_prep, count=1)

                    if cond_warn and not warned_cond_once:
                        _log(f"WARNING: {cond_warn}")
                        warned_cond_once = True

                    with torch.enable_grad():
                        captured_output["v"] = None
                        blocks_before = (
                            profiler.times.get("prefix_fwd", 0.0) + profiler.times.get("grad_fwd", 0.0)
                            if profile_this_step
                            else 0.0
                        )
                        t_apply = profiler.start()
                        _ = base_model.apply_model(
                            x_t_in,
                            sigma,
                            transformer_options={"cond_or_uncond": [0], "sigmas": sigma},
                            **c_kwargs,
                        )

                        model_pred = captured_output["v"]
                        if model_pred is None:
                            raise RuntimeError("Failed to capture model_output from model_sampling.calculate_denoised.")

                        # Sign-invariant exact float32 velocity/epsilon residual via native calculate_denoised
                        denoised_f32 = orig_calc_denoised(sigma, model_pred.float(), x_t_f32)
                        sigma_view = sigma.view(-1, *([1] * (x0.ndim - 1))).clamp_min(1e-3)
                        err = (denoised_f32 - x0) / sigma_view

                        if loss_type == "huber":
                            # 2.0 * huber(delta=1.0) equals MSE for |err|<=1.0 while capping outlier spikes
                            loss = 2.0 * F.huber_loss(err, torch.zeros_like(err), delta=1.0)
                        else:
                            loss = torch.mean(err * err)

                        if profile_this_step:
                            profiler.sync()
                            apply_total = time.perf_counter() - t_apply
                            blocks_after = profiler.times.get("prefix_fwd", 0.0) + profiler.times.get("grad_fwd", 0.0)
                            blocks_delta = max(0.0, blocks_after - blocks_before)
                            profiler.times["head_loss"] = profiler.times.get("head_loss", 0.0) + max(
                                0.0, apply_total - blocks_delta
                            )

                        if run_integrity:
                            with torch.no_grad():
                                pred_v = (x_t_f32 - denoised_f32) / sigma_view
                                tgt_v = (x_t_f32 - x0) / sigma_view
                                cos_sim = float(
                                    F.cosine_similarity(pred_v.flatten(), tgt_v.flatten(), dim=0).item()
                                )
                                _log(
                                    f"Step {global_step} sanity: sigma={last_sigma_val:.3f} | "
                                    f"pred_std={pred_v.std().item():.3f} | tgt_std={tgt_v.std().item():.3f} | "
                                    f"cos_sim={cos_sim:+.3f} | cond_keys={sorted(c_kwargs.keys())}"
                                )
                                del pred_v, tgt_v

                        scaled_loss = loss / float(grad_accum)
                        t_bwd = profiler.start()
                        scaled_loss.backward()
                        profiler.stop("backward", t_bwd, count=1)

                    if run_integrity and RUNTIME.integrity_check is not None:
                        ic = RUNTIME.integrity_check
                        RUNTIME.integrity_check = None
                        dq_errs = ic["dequant_errs"]
                        rec_errs = ic["recompute_errs"]
                        inp_blks = ic["inplace_blocks"]

                        dq_summary = "n/a"
                        if dq_errs:
                            worst_dq = max(dq_errs, key=lambda e: e[1])
                            dq_summary = f"max={worst_dq[1]:.4f} ({worst_dq[2]})"
                        rec_summary = "n/a"
                        if rec_errs:
                            worst_rec = max(rec_errs, key=lambda e: e[1])
                            rec_summary = f"max={worst_rec[1]:.4f} (block {worst_rec[0]})"

                        _log(
                            f"Step {global_step} integrity: dequant_err={dq_summary} | "
                            f"recompute_err={rec_summary} | inplace_shielded={len(inp_blks)} blocks"
                            + (" | FALLBACK: forced dequant forward" if RUNTIME.force_dequant_forward else "")
                        )
                        if inp_blks:
                            _log(f"  |- Shield prevented in-place tensor corruption in {len(inp_blks)} blocks.")
                        if dq_errs and max(e[1] for e in dq_errs) > 0.05:
                            _log(
                                f"  |- WARNING: High dequant_err ({worst_dq[1]:.4f} on {worst_dq[0]}, layout={worst_dq[2]})."
                            )
                        if rec_errs and max(e[1] for e in rec_errs) > 0.05:
                            _log(
                                f"  |- WARNING: High recompute_err ({worst_rec[1]:.4f} on block {worst_rec[0]})."
                            )

                    step_loss_val += float(loss.detach().item()) / float(grad_accum)
                    del x0, noise, x_t_f32, x_t_in, c_kwargs, model_pred, denoised_f32, err, loss, scaled_loss

                if local_step == 1:
                    got_grad = sum(
                        1 for p in trainable_params if p.grad is not None and torch.isfinite(p.grad).all()
                    )
                    _log(
                        f"Step {global_step} grad check: {got_grad}/{len(trainable_params)} "
                        f"LoRA tensors received finite gradients."
                    )

                used_lr = scheduler.get_last_lr()[0]
                t_opt = profiler.start()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
                profiler.stop("opt", t_opt, count=1)
                actual_end_step = global_step

                if profile_this_step:
                    profiler.sync()
                    step_wall_sec = time.perf_counter() - t_step_wall
                    label = "cold" if local_step == 1 else "steady"
                    _log(profiler.format_report(global_step, step_wall_sec, label))
                    profiler.enabled = False

                ema_loss = step_loss_val if ema_loss is None else (0.95 * ema_loss + 0.05 * step_loss_val)
                pbar.update(1)

                should_log = (local_step == 1) or (local_step % log_interval == 0) or (local_step == steps)
                should_check_spec = should_log or (
                    max_spectral_stop > 0.0 and (local_step % spec_check_interval == 0)
                )

                if should_check_spec:
                    last_spec_stats = compute_lora_spectral_metrics(lora_wrappers)
                    if max_spectral_stop > 0.0 and last_spec_stats[0] >= max_spectral_stop:
                        early_stopped = True
                        should_log = True

                if should_log:
                    elapsed = time.time() - t_loop_start
                    sec_per_step = elapsed / local_step
                    vram_peak_mb = (
                        torch.cuda.max_memory_allocated(gpu_device) / (1024.0 * 1024.0)
                        if gpu_device.type == "cuda"
                        else 0.0
                    )
                    step_tag = (
                        f"Step {global_step:4d}/{planned_end_step} (+{local_step}/{steps})"
                        if start_step > 0
                        else f"Step {global_step:4d}/{planned_end_step}"
                    )
                    _log(
                        f"{step_tag} | loss={step_loss_val:.4f} (s={last_sigma_val:.2f}) | "
                        f"ema={ema_loss:.4f} | spec={last_spec_stats[0]:.2f} | "
                        f"lr={used_lr:.2e} | {sec_per_step:.2f}s/it | peakVRAM={vram_peak_mb:.0f}MB"
                    )

                if early_stopped:
                    _log(
                        f"Early stop triggered at step {global_step} (local {local_step}/{steps}): "
                        f"spec_max={last_spec_stats[0]:.3f} [{last_spec_stats[3]}] >= "
                        f"max_spectral_stop={max_spectral_stop:.2f}."
                    )
                    pbar.update_absolute(steps)
                    break

            # -----------------------------------------------------------------
            # Export Clean LORA_MODEL Dictionary on CPU (training_adapter excluded!)
            # -----------------------------------------------------------------
            final_spec_max, final_spec_mean, final_rms_mean, final_peak_key = (
                last_spec_stats if last_spec_stats[3] else compute_lora_spectral_metrics(lora_wrappers)
            )
            _log(format_lora_health_report(final_spec_max, final_spec_mean, final_rms_mean, final_peak_key))

            out_dtype_map = {
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
                "fp32": torch.float32,
            }
            export_dtype = out_dtype_map.get(save_dtype, torch.bfloat16)

            for w in lora_wrappers:
                lora_state_dict[f"{w.full_key}.lora_down.weight"] = (
                    w.lora_down.detach().to(device=cpu_device, dtype=export_dtype).contiguous()
                )
                lora_state_dict[f"{w.full_key}.lora_up.weight"] = (
                    w.lora_up.detach().to(device=cpu_device, dtype=export_dtype).contiguous()
                )
                lora_state_dict[f"{w.full_key}.alpha"] = torch.tensor(float(w.alpha), dtype=torch.float32)

        finally:
            # Always clear runtime hooks and restore base model cleanly before binding check or exit
            RUNTIME.reset()
            model_sampling.calculate_denoised = orig_calc_denoised
            if hasattr(mm, "in_training"):
                mm.in_training = orig_in_training

            for mod, attr, orig_val in rope_restores:
                try:
                    setattr(mod, attr, orig_val)
                except Exception:
                    pass

            for b_idx, orig_blk in enumerate(original_blocks):
                cur_blk = primary_blocks[b_idx]
                if isinstance(cur_blk, SwappedBlockWrapper):
                    cur_blk._to_cpu()
                primary_blocks[b_idx] = orig_blk

            for parent_mod, leaf_name, orig_lin in replaced_linears:
                setattr(parent_mod, leaf_name, orig_lin)

            for p in diffusion_model.parameters():
                if id(p) in orig_requires_grad:
                    try:
                        p.requires_grad_(orig_requires_grad[id(p)])
                    except RuntimeError:
                        pass

            try:
                diffusion_model.to(device=offload_device)
            except Exception:
                try:
                    diffusion_model.to(device=cpu_device)
                except Exception:
                    pass

            gc.collect()
            if gpu_device.type == "cuda":
                torch.cuda.empty_cache()

        # Verify ComfyUI LoRA key binding against the restored clean base_model
        if lora_state_dict:
            _log(verify_comfy_lora_binding(base_model, lora_state_dict, len(lora_wrappers)))

        total_time = time.time() - t_start
        peak_mb = (
            torch.cuda.max_memory_allocated(gpu_device) / (1024.0 * 1024.0)
            if gpu_device.type == "cuda"
            else 0.0
        )
        _log(
            f"Training complete in {total_time:.1f}s | End step: {actual_end_step}"
            + (" (early-stopped)" if early_stopped else "")
            + f" | Exported {len(lora_wrappers)} LoRA layers ({len(lora_state_dict)} tensors, {save_dtype}) | "
            f"Peak VRAM: {peak_mb:.0f} MB"
        )

        return (lora_state_dict, "\n".join(log_lines), int(actual_end_step))