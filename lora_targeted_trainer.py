import functools
import gc
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.model_sampling
import comfy.ops
import comfy.utils


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
STANDARD_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_REGISTERED_CK_AUTOGRAD: Set[str] = set()

# Runtime hooks for per-block dequant cache, micro-profiler, and step-1 integrity check (always reset in finally:)
_ACTIVE_DEQUANT_CACHE: Optional[Dict[int, Tuple[torch.Tensor, Optional[torch.Tensor]]]] = None
_ACTIVE_PROFILER: Optional["_StepProfiler"] = None
_ACTIVE_INTEGRITY_CHECK: Optional[Dict[str, Any]] = None
_FORCE_DEQUANT_FORWARD: bool = False


# =============================================================================
# Lightweight Step Micro-Profiler (Active Only on Local Steps 1-2, Zero Overhead After)
# =============================================================================

class _StepProfiler:
    """Measures accurate CUDA wall-time breakdown on profiled steps with zero overhead afterward."""

    def __init__(self, gpu_device: torch.device):
        self.gpu_device = gpu_device
        self.enabled = False
        self.times: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}

    def begin_step(self, enable: bool) -> None:
        self.enabled = enable
        self.times.clear()
        self.counts.clear()

    def _sync(self) -> None:
        if self.gpu_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.gpu_device)

    def start(self) -> float:
        if not self.enabled:
            return 0.0
        self._sync()
        return time.perf_counter()

    def stop(self, name: str, t0: float, count: int = 1) -> None:
        if not self.enabled:
            return
        self._sync()
        dt = time.perf_counter() - t0
        self.times[name] = self.times.get(name, 0.0) + dt
        self.counts[name] = self.counts.get(name, 0) + count

    def inc(self, name: str, delta: int = 1) -> None:
        if not self.enabled:
            return
        self.counts[name] = self.counts.get(name, 0) + delta

    def format_report(self, step: int, total_sec: float, label: str) -> str:
        def _fmt(key: str) -> str:
            v = self.times.get(key, 0.0)
            return f"{v * 1000.0:.0f}ms" if v < 1.0 else f"{v:.2f}s"

        line1 = (
            f"Profile (step {step}, {label}): total={total_sec:.2f}s | "
            f"prep={_fmt('prep')} | prefix_fwd={_fmt('prefix_fwd')} | "
            f"grad_fwd={_fmt('grad_fwd')} | head_loss={_fmt('head_loss')} | "
            f"backward={_fmt('backward')} | opt={_fmt('opt')}"
        )
        swap_c = self.counts.get("swap_gpu", 0)
        dq_miss = self.counts.get("dequant_miss", 0)
        dq_hit = self.counts.get("dequant_hit", 0)
        rope_c = self.counts.get("rope_torch", 0)
        line2 = (
            f"  |- details: swap_gpu={_fmt('swap_gpu')} ({swap_c}x) | "
            f"dequant={_fmt('dequant')} (miss={dq_miss}, cache_hit={dq_hit}) | "
            f"rope_torch={_fmt('rope_torch')} ({rope_c}x) | "
            f"bwd_recompute={_fmt('bwd_recompute')} | bwd_grad={_fmt('bwd_grad')}"
        )
        return f"{line1}\n{line2}"


def _prof_start() -> float:
    prof = _ACTIVE_PROFILER
    return prof.start() if (prof is not None and prof.enabled) else 0.0


def _prof_stop(name: str, t0: float, count: int = 1) -> None:
    prof = _ACTIVE_PROFILER
    if prof is not None and prof.enabled:
        prof.stop(name, t0, count=count)


def _prof_inc(name: str, delta: int = 1) -> None:
    prof = _ACTIVE_PROFILER
    if prof is not None and prof.enabled:
        prof.inc(name, delta=delta)


def _extract_primary_tensor(obj: Any) -> Optional[torch.Tensor]:
    """Extracts the first floating-point tensor from a tensor or tuple/list of tensors."""
    if isinstance(obj, torch.Tensor) and obj.is_floating_point():
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if isinstance(item, torch.Tensor) and item.is_floating_point():
                return item
    return None


# =============================================================================
# Differentiable RoPE Bridge for comfy_kitchen Custom Ops
# =============================================================================

def _torch_apply_rope1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Pure differentiable PyTorch implementation of ComfyUI RoPE (2x2 rotation matrix or complex)."""
    t0 = _prof_start()
    try:
        if freqs_cis.ndim >= 2 and freqs_cis.shape[-1] == 2 and freqs_cis.shape[-2] == 2:
            x_ = x.to(dtype=freqs_cis.dtype).reshape(*x.shape[:-1], -1, 1, 2)
            x_out = freqs_cis[..., 0] * x_[..., 0] + freqs_cis[..., 1] * x_[..., 1]
            return x_out.reshape(*x.shape).to(dtype=x.dtype)
        if freqs_cis.is_complex():
            x_ = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
            x_out = torch.view_as_real(x_ * freqs_cis).flatten(-2)
            return x_out.to(dtype=x.dtype)
        raise RuntimeError(
            f"Unsupported freqs_cis format for differentiable RoPE: shape={tuple(freqs_cis.shape)}, dtype={freqs_cis.dtype}"
        )
    finally:
        _prof_stop("rope_torch", t0, count=1)


def _torch_apply_rope_backward_single(
    grad_y: Optional[torch.Tensor],
    freqs_cis: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Exact transpose Jacobian of RoPE for custom-op autograd registration."""
    if grad_y is None:
        return None
    if freqs_cis.ndim >= 2 and freqs_cis.shape[-1] == 2 and freqs_cis.shape[-2] == 2:
        return _torch_apply_rope1(grad_y, freqs_cis.transpose(-1, -2))
    if freqs_cis.is_complex():
        return _torch_apply_rope1(grad_y, freqs_cis.conj())
    raise RuntimeError(
        f"Unsupported freqs_cis format for RoPE backward: shape={tuple(freqs_cis.shape)}, dtype={freqs_cis.dtype}"
    )


def _ensure_comfy_kitchen_rope_autograd() -> int:
    """
    Registers analytical autograd formulas for torch.ops.comfy_kitchen.apply_rope / apply_rope1
    as a fallback for direct custom-op calls. Safe and idempotent per Python process.
    """
    registered = 0
    ck_ns = getattr(torch.ops, "comfy_kitchen", None)
    if ck_ns is None or not hasattr(torch.library, "register_autograd"):
        return 0

    for op_name in ("apply_rope", "apply_rope1"):
        full_op = f"comfy_kitchen::{op_name}"
        if full_op in _REGISTERED_CK_AUTOGRAD:
            continue
        op_packet = getattr(ck_ns, op_name, None)
        if op_packet is None:
            continue
        op_overload = getattr(op_packet, "default", None)
        if op_overload is None:
            continue

        try:
            schema = getattr(op_overload, "_schema", None)
            n_args = len(schema.arguments) if schema is not None else (3 if op_name == "apply_rope" else 2)

            if op_name == "apply_rope" and n_args >= 3:
                extra_nones = (None,) * (n_args - 3)

                def _setup_rope(ctx, inputs, output):
                    ctx.save_for_backward(inputs[2])

                def _bwd_rope(ctx, grad_xq, grad_xk, _extra=extra_nones):
                    (freqs_cis,) = ctx.saved_tensors
                    gxq = _torch_apply_rope_backward_single(grad_xq, freqs_cis)
                    gxk = _torch_apply_rope_backward_single(grad_xk, freqs_cis)
                    return (gxq, gxk, None) + _extra

                torch.library.register_autograd(full_op, _bwd_rope, setup_context=_setup_rope)
                _REGISTERED_CK_AUTOGRAD.add(full_op)
                registered += 1

            elif op_name == "apply_rope1" and n_args >= 2:
                extra_nones = (None,) * (n_args - 2)

                def _setup_rope1(ctx, inputs, output):
                    ctx.save_for_backward(inputs[1])

                def _bwd_rope1(ctx, grad_x, _extra=extra_nones):
                    (freqs_cis,) = ctx.saved_tensors
                    gx = _torch_apply_rope_backward_single(grad_x, freqs_cis)
                    return (gx, None) + _extra

                torch.library.register_autograd(full_op, _bwd_rope1, setup_context=_setup_rope1)
                _REGISTERED_CK_AUTOGRAD.add(full_op)
                registered += 1
        except Exception:
            _REGISTERED_CK_AUTOGRAD.add(full_op)

    return registered


def _patch_comfy_kitchen_rope() -> List[Tuple[Any, str, Any]]:
    """
    Temporarily wraps comfy_kitchen.apply_rope / apply_rope1 (and any comfy.* imports of them)
    so grad-enabled calls execute differentiable pure-PyTorch RoPE while no_grad calls keep fast kernels.
    """
    restores: List[Tuple[Any, str, Any]] = []
    ck = sys.modules.get("comfy_kitchen")
    if ck is None:
        return restores

    target_wrappers: Dict[int, Any] = {}

    orig_rope = getattr(ck, "apply_rope", None)
    if callable(orig_rope):
        def _grad_safe_apply_rope(*args, **kwargs):
            if torch.is_grad_enabled():
                if len(args) >= 3:
                    xq, xk, freqs_cis = args[0], args[1], args[2]
                else:
                    xq = args[0] if len(args) > 0 else kwargs.get("xq", kwargs.get("q"))
                    xk = args[1] if len(args) > 1 else kwargs.get("xk", kwargs.get("k"))
                    freqs_cis = args[2] if len(args) > 2 else kwargs.get("freqs_cis", kwargs.get("pe"))
                if (
                    isinstance(xq, torch.Tensor)
                    and isinstance(xk, torch.Tensor)
                    and isinstance(freqs_cis, torch.Tensor)
                    and (xq.requires_grad or xk.requires_grad)
                ):
                    return _torch_apply_rope1(xq, freqs_cis), _torch_apply_rope1(xk, freqs_cis)
            return orig_rope(*args, **kwargs)

        target_wrappers[id(orig_rope)] = _grad_safe_apply_rope

    orig_rope1 = getattr(ck, "apply_rope1", None)
    if callable(orig_rope1):
        def _grad_safe_apply_rope1(*args, **kwargs):
            if torch.is_grad_enabled():
                if len(args) >= 2:
                    x, freqs_cis = args[0], args[1]
                else:
                    x = args[0] if len(args) > 0 else kwargs.get("x")
                    freqs_cis = args[1] if len(args) > 1 else kwargs.get("freqs_cis", kwargs.get("pe"))
                if (
                    isinstance(x, torch.Tensor)
                    and isinstance(freqs_cis, torch.Tensor)
                    and x.requires_grad
                ):
                    return _torch_apply_rope1(x, freqs_cis)
            return orig_rope1(*args, **kwargs)

        target_wrappers[id(orig_rope1)] = _grad_safe_apply_rope1

    if not target_wrappers:
        return restores

    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not (
            mod_name == "comfy_kitchen"
            or mod_name.startswith("comfy_kitchen.")
            or mod_name.startswith("comfy.")
        ):
            continue
        for attr in ("apply_rope", "apply_rope1"):
            val = getattr(mod, attr, None)
            if val is not None and id(val) in target_wrappers:
                setattr(mod, attr, target_wrappers[id(val)])
                restores.append((mod, attr, val))

    return restores


# =============================================================================
# Inference-Mode Bypass & Tensor Sanitization
# =============================================================================

def _disable_inference_mode(fn):
    """Exits ComfyUI's outer torch.inference_mode() wrapper so autograd is active during training."""
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        with torch.inference_mode(False):
            return fn(*args, **kwargs)
    return _wrapped


def _clone_if_inference(val: Any) -> Any:
    """Converts inference-mode tensors into regular autograd-compatible tensors."""
    if isinstance(val, torch.Tensor):
        return val.detach().clone() if val.is_inference() else val
    if isinstance(val, list):
        return [_clone_if_inference(x) for x in val]
    if isinstance(val, tuple):
        return tuple(_clone_if_inference(x) for x in val)
    if isinstance(val, dict):
        return {k: _clone_if_inference(v) for k, v in val.items()}
    return val


def _de_inference_standard_tensors(module: nn.Module) -> int:
    """Clones standard float params/buffers created in inference_mode so autograd can save them for backward."""
    fixed = 0
    for mod in module.modules():
        if isinstance(mod, QuantSafeLoRALinear):
            continue
        for p_name, p in list(mod._parameters.items()):
            if (
                p is not None
                and p.dtype in STANDARD_FLOAT_DTYPES
                and type(p.data) is torch.Tensor
                and p.is_inference()
            ):
                mod._parameters[p_name] = nn.Parameter(p.detach().clone(), requires_grad=False)
                fixed += 1
        for b_name, b in list(mod._buffers.items()):
            if (
                b is not None
                and b.dtype in STANDARD_FLOAT_DTYPES
                and type(b) is torch.Tensor
                and b.is_inference()
            ):
                mod._buffers[b_name] = b.detach().clone()
                fixed += 1
    return fixed


# =============================================================================
# Block Parsing, Resume-Aware Auto-LR & Architecture Discovery
# =============================================================================

def parse_block_spec(spec: str, total_blocks: int) -> Set[int]:
    """Parses strings like '8-13', '9-14', '0, 10-15', or 'all' into block indices."""
    text = (spec or "").strip().lower()
    if not text or text == "all":
        return set(range(total_blocks))

    selected: Set[int] = set()
    text = text.replace("..", "-")
    for part in re.split(r"[,;\s]+", text):
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            try:
                start = int(bounds[0])
                end = int(bounds[1])
                if start > end:
                    start, end = end, start
                for idx in range(max(0, start), min(total_blocks - 1, end) + 1):
                    selected.add(idx)
            except ValueError:
                continue
        else:
            try:
                idx = int(part)
                if 0 <= idx < total_blocks:
                    selected.add(idx)
            except ValueError:
                continue
    return selected


def compute_auto_learning_rate(
    num_trained_layers: int,
    full_model_ref_layers: int,
    start_step: int,
    steps: int,
    rank: int,
    alpha: float,
    grad_accum: int,
    optimizer_name: str,
    lr_scheduler: str,
    is_resumed: bool,
) -> Tuple[float, str]:
    """
    Computes a burn-safe LoRA learning rate from layer coverage, total virtual step horizon
    (start_step + steps), LoRA alpha/rank scale, grad_accum, scheduler, optimizer, and resume state.
    """
    base_lr = 8.0e-5

    # Scale gently when training a narrow subset of blocks/submodules
    layer_ratio = float(max(1, full_model_ref_layers)) / float(max(1, num_trained_layers))
    layer_factor = min(2.20, max(0.80, layer_ratio ** 0.30))

    # Always use TOTAL virtual step horizon (floor=200) so short test/cascade runs never spike LR
    horizon_steps = max(200, int(start_step) + int(steps))
    step_factor = min(1.45, max(0.50, (600.0 / float(horizon_steps)) ** 0.35))

    # Compensate for alpha/rank scaling factor
    lora_scale = max(1e-3, float(alpha) / float(max(1, rank)))
    scale_factor = min(2.00, max(0.50, (1.0 / lora_scale) ** 0.50))

    # Larger effective batch tolerates slightly higher LR
    accum_factor = min(2.00, float(max(1, grad_accum)) ** 0.35)

    # Cosine decay averages lower effective LR over the run; inverse_sqrt decays dynamically via start_step
    sched_factor = 1.20 if lr_scheduler == "cosine" else 1.00

    # Resume / cascade damping:
    # - For inverse_sqrt & cosine with start_step > 0, _lr_lambda already decays along global step.
    # - For constant_with_warmup (or resume_lora with start_step == 0), apply smooth monotonic damping.
    resume_factor = 1.00
    if is_resumed:
        if lr_scheduler == "constant_with_warmup":
            eff_start = int(start_step) if start_step > 0 else 200
            resume_factor = min(0.85, max(0.35, 1.0 / math.sqrt(1.0 + float(eff_start) / 300.0)))
        elif start_step == 0:
            # Resumed LoRA attached without start_step -> apply conservative damping
            resume_factor = 0.70

    # Factored Adafactor uses RMS-normalized steps and needs higher nominal LR than AdamW
    opt_factor = 2.50 if optimizer_name == "Adafactor" else 1.00

    raw_lr = (
        base_lr
        * layer_factor
        * step_factor
        * scale_factor
        * accum_factor
        * sched_factor
        * resume_factor
        * opt_factor
    )
    max_cap = 1.0e-3 if optimizer_name == "Adafactor" else 3.5e-4
    min_cap = 2.0e-5 if optimizer_name == "Adafactor" else 1.5e-5
    final_lr = min(max_cap, max(min_cap, raw_lr))

    detail = (
        f"Auto-LR: {final_lr:.2e} "
        f"(layers={num_trained_layers}/{full_model_ref_layers} [{layer_factor:.2f}x], "
        f"horizon={horizon_steps} [{step_factor:.2f}x], scale={lora_scale:.2f} [{scale_factor:.2f}x], "
        f"accum={grad_accum} [{accum_factor:.2f}x], sched={lr_scheduler} [{sched_factor:.2f}x], "
        f"resume={'Y' if is_resumed else 'N'} [{resume_factor:.2f}x], opt={optimizer_name} [{opt_factor:.2f}x])"
    )
    return final_lr, detail


def discover_dit_block_lists(diffusion_model: nn.Module) -> List[Tuple[str, nn.ModuleList]]:
    """Finds top-level transformer block ModuleLists (e.g., Krea2 'blocks', ZIT 'layers', FLUX 'double_blocks')."""
    preferred_names = [
        "blocks",
        "layers",
        "transformer_blocks",
        "joint_blocks",
        "double_blocks",
        "single_blocks",
    ]
    found: List[Tuple[str, nn.ModuleList]] = []
    seen_ids: Set[int] = set()

    for name in preferred_names:
        sub = getattr(diffusion_model, name, None)
        if isinstance(sub, nn.ModuleList) and len(sub) > 0 and id(sub) not in seen_ids:
            found.append((name, sub))
            seen_ids.add(id(sub))

    if found:
        return found

    candidates: List[Tuple[int, str, nn.ModuleList]] = []
    for name, child in diffusion_model.named_children():
        if isinstance(child, nn.ModuleList) and len(child) >= 4:
            candidates.append((len(child), name, child))
    if candidates:
        candidates.sort(key=lambda x: -x[0])
        _, name, mlist = candidates[0]
        return [(name, mlist)]

    return []


def match_submodule_filter(rel_name: str, filter_mode: str) -> bool:
    """Filters target linear layers inside a transformer block by submodule role."""
    low = rel_name.lower()
    parts = set(re.split(r"[._]+", low))
    is_mod_or_norm = (
        any(tok in parts for tok in ("mod", "adaln", "modulation"))
        or any("norm" in p for p in parts)
    )

    if filter_mode == "all_linear":
        return True
    if filter_mode == "attn_only":
        return ("attn" in parts or "attention" in parts) and not is_mod_or_norm
    if filter_mode == "mlp_only":
        return any(tok in parts for tok in ("mlp", "ff", "feedforward")) and not is_mod_or_norm
    return not is_mod_or_norm


def _is_linear_like(mod: nn.Module) -> bool:
    """Detects standard nn.Linear and custom 4-bit/8-bit quantized Linear modules."""
    if isinstance(mod, QuantSafeLoRALinear):
        return False
    if isinstance(mod, nn.Linear):
        return True

    cls_name = type(mod).__name__.lower()
    if any(
        bad in cls_name
        for bad in ("norm", "embed", "conv", "act", "gelu", "silu", "relu", "dropout", "rope", "rotary")
    ):
        return False

    if "linear" in cls_name:
        return True

    if len(list(mod.children())) == 0:
        has_dims = hasattr(mod, "in_features") and hasattr(mod, "out_features")
        has_weight = any(
            getattr(mod, attr, None) is not None
            for attr in ("weight", "qweight", "weight_packed", "W_q")
        )
        if has_dims and has_weight:
            return True

    return False


def _is_quantized_linear(mod: nn.Module) -> bool:
    """Returns True if a linear-like module stores quantized/non-standard weights."""
    if not isinstance(mod, nn.Linear):
        return True
    w = getattr(mod, "weight", None)
    if w is None:
        return True
    if type(w) not in (torch.Tensor, nn.Parameter):
        return True
    if w.dtype not in STANDARD_FLOAT_DTYPES:
        return True
    if getattr(mod, "weight_scale", None) is not None or getattr(mod, "scale_weight", None) is not None:
        return True
    return False


def _collect_linear_targets(root_mod: nn.Module) -> List[Tuple[nn.Module, str, str, nn.Module]]:
    """Recursively collects linear-like modules without descending into already matched leaves."""
    results: List[Tuple[nn.Module, str, str, nn.Module]] = []

    def _walk(parent: nn.Module, prefix: str):
        for child_name, child_mod in parent.named_children():
            rel_path = f"{prefix}.{child_name}" if prefix else child_name
            if _is_linear_like(child_mod):
                results.append((parent, child_name, rel_path, child_mod))
            else:
                _walk(child_mod, rel_path)

    _walk(root_mod, "")
    return results


def _format_module_dump(mod: nn.Module, limit: int = 40) -> str:
    """Formats a compact diagnostic dump of child module classes and weight types."""
    lines = []
    for n, m in mod.named_modules():
        if not n:
            continue
        w = getattr(m, "weight", None)
        w_info = (
            f"{type(w).__name__}({getattr(w, 'dtype', '?')}, {tuple(w.shape)})"
            if isinstance(w, torch.Tensor)
            else str(type(w).__name__)
        )
        lines.append(f"  {n}: {type(m).__name__} | weight={w_info}")
        if len(lines) >= limit:
            break
    return "\n".join(lines)


# =============================================================================
# Quantization-Safe Linear Autograd, Per-Block Dequant Cache & LoRA Wrapper
# =============================================================================

def _dequantize_linear_weight(
    base_module: nn.Module,
    target_device: torch.device,
    target_dtype: torch.dtype,
    sample_x: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Dequantizes a frozen base Linear weight (nvfp4, mxfp8, asym_w4a8_int8, fp8_scaled, bnb 4-bit, GGML, etc.)
    into a dense compute tensor without mutating the underlying quantized storage.
    """
    weight = getattr(base_module, "weight", None)
    bias = getattr(base_module, "bias", None)
    w_dense: Optional[torch.Tensor] = None
    attempt_errors: List[str] = []

    # 1. Module-level dequantize() method
    if hasattr(base_module, "dequantize") and callable(base_module.dequantize):
        try:
            w_tmp = base_module.dequantize()
            if isinstance(w_tmp, torch.Tensor):
                w_dense = w_tmp.to(device=target_device, dtype=target_dtype)
        except Exception as e:
            attempt_errors.append(f"module.dequantize(): {e}")

    # 2. Native tensor subclasses with .dequantize() (ComfyUI QuantizedTensor nvfp4/mxfp8, torchao)
    if w_dense is None and weight is not None and hasattr(weight, "dequantize") and callable(weight.dequantize):
        try:
            w_tmp = weight.dequantize()
            if isinstance(w_tmp, torch.Tensor):
                w_dense = w_tmp.to(device=target_device, dtype=target_dtype)
        except Exception as e:
            attempt_errors.append(f"weight.dequantize(): {e}")

    # 3. ComfyUI-GGUF GGMLOps.Linear.get_weight()
    if w_dense is None and weight is not None and hasattr(base_module, "get_weight") and callable(base_module.get_weight):
        try:
            w_tmp = base_module.get_weight(weight, target_dtype)
            if isinstance(w_tmp, torch.Tensor):
                w_dense = w_tmp.to(device=target_device, dtype=target_dtype)
        except Exception as e:
            attempt_errors.append(f"module.get_weight(): {e}")

    # 4. bitsandbytes Params4bit
    if w_dense is None and weight is not None and getattr(weight, "quant_state", None) is not None:
        try:
            import bitsandbytes as bnb
            w_tmp = bnb.functional.dequantize_4bit(weight.data, weight.quant_state)
            w_dense = w_tmp.to(device=target_device, dtype=target_dtype)
        except Exception as e:
            attempt_errors.append(f"bnb.dequantize_4bit(): {e}")

    # 5. ComfyUI cast_bias_weight fallback (handles ComfyUI scaled FP8 / custom ops)
    if w_dense is None and getattr(base_module, "comfy_cast_weights", False) and sample_x is not None:
        try:
            w_cast, b_cast = comfy.ops.cast_bias_weight(base_module, sample_x)
            if hasattr(w_cast, "dequantize") and callable(w_cast.dequantize):
                w_cast = w_cast.dequantize()
            if isinstance(w_cast, torch.Tensor) and w_cast.is_floating_point():
                w_dense = w_cast.to(device=target_device, dtype=target_dtype)
                b_dense = b_cast.to(device=target_device, dtype=target_dtype) if isinstance(b_cast, torch.Tensor) else None
                return w_dense, b_dense
        except Exception as e:
            attempt_errors.append(f"comfy.ops.cast_bias_weight(): {e}")

    # 6. Standard float / FP8 tensor with optional weight_scale attribute
    if w_dense is None:
        if weight is None or not isinstance(weight, torch.Tensor) or not weight.is_floating_point():
            attrs = {}
            for k, v in vars(base_module).items():
                if k.startswith("_"):
                    continue
                attrs[k] = (
                    f"{type(v).__name__}({getattr(v, 'dtype', '?')}, {tuple(v.shape)})"
                    if isinstance(v, torch.Tensor)
                    else type(v).__name__
                )
            for k, v in base_module._parameters.items():
                if v is not None:
                    attrs[f"param.{k}"] = f"{type(v).__name__}({v.dtype}, {tuple(v.shape)})"
            for k, v in base_module._buffers.items():
                if v is not None:
                    attrs[f"buf.{k}"] = f"{type(v).__name__}({v.dtype}, {tuple(v.shape)})"
            raise RuntimeError(
                f"Cannot dequantize {type(base_module).__name__} (packed/non-float weight). "
                f"Errors={attempt_errors} | State={attrs}"
            )

        w_dense = weight.to(device=target_device, dtype=target_dtype)
        scale = getattr(base_module, "weight_scale", None)
        if scale is None:
            scale = getattr(base_module, "scale_weight", None)
        if scale is not None and isinstance(scale, torch.Tensor):
            s = scale.to(device=target_device, dtype=target_dtype)
            if s.ndim == 1 and s.shape[0] == w_dense.shape[0]:
                s = s.view(-1, 1)
            w_dense = w_dense * s

    b_dense = None
    if bias is not None and isinstance(bias, torch.Tensor):
        if hasattr(bias, "dequantize") and callable(bias.dequantize):
            b_dense = bias.dequantize().to(device=target_device, dtype=target_dtype)
        else:
            b_dense = bias.to(device=target_device, dtype=target_dtype)

    return w_dense, b_dense


def _infer_linear_dims(base_module: nn.Module, probe_device: torch.device) -> Tuple[int, int]:
    """Determines (out_features, in_features) for standard and 4-bit quantized linear modules."""
    out_f = getattr(base_module, "out_features", None)
    in_f = getattr(base_module, "in_features", None)
    if isinstance(out_f, int) and isinstance(in_f, int) and out_f > 0 and in_f > 0:
        return out_f, in_f

    w = getattr(base_module, "weight", None)
    if isinstance(w, torch.Tensor) and w.ndim == 2 and w.is_floating_point():
        return int(w.shape[0]), int(w.shape[1])

    orig_device = w.device if isinstance(w, torch.Tensor) else torch.device("cpu")
    try:
        if orig_device != probe_device:
            base_module.to(device=probe_device)
        w_probe, _ = _dequantize_linear_weight(base_module, probe_device, torch.float16)
        dims = (int(w_probe.shape[0]), int(w_probe.shape[1]))
        del w_probe
        return dims
    finally:
        if orig_device != probe_device:
            base_module.to(device=orig_device)


class QuantSafeFrozenLinearFn(torch.autograd.Function):
    """
    Custom autograd function for frozen quantized Linear layers.
    When per-block dequantization cache is active (inside SwappedCheckpointFn.backward),
    each layer is dequantized once during recompute and reused immediately during backward.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, base_module: nn.Module, compute_dtype: torch.dtype):
        ctx.base_module = base_module
        ctx.compute_dtype = compute_dtype
        ctx.x_dtype = x.dtype

        x_c = x.to(dtype=compute_dtype)
        cache = _ACTIVE_DEQUANT_CACHE
        mod_id = id(base_module)

        if cache is not None and mod_id in cache:
            w, b = cache[mod_id]
            _prof_inc("dequant_hit", 1)
        else:
            t0 = _prof_start()
            w, b = _dequantize_linear_weight(base_module, x.device, compute_dtype, sample_x=x_c)
            _prof_stop("dequant", t0, count=1)
            _prof_inc("dequant_miss", 1)
            if cache is not None:
                cache[mod_id] = (w, b)

        out = F.linear(x_c, w, b)
        if cache is None:
            del w, b
        return out.to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        base_module = ctx.base_module
        compute_dtype = ctx.compute_dtype

        go_c = grad_output.to(dtype=compute_dtype)
        cache = _ACTIVE_DEQUANT_CACHE
        mod_id = id(base_module)

        if cache is not None and mod_id in cache:
            w, _ = cache[mod_id]
            _prof_inc("dequant_hit", 1)
        else:
            t0 = _prof_start()
            w, _ = _dequantize_linear_weight(base_module, grad_output.device, compute_dtype, sample_x=go_c)
            _prof_stop("dequant", t0, count=1)
            _prof_inc("dequant_miss", 1)

        # y = x @ W^T + b  =>  dL/dx = dL/dy @ W
        grad_x = torch.matmul(go_c, w)
        if cache is None:
            del w
        return grad_x.to(dtype=ctx.x_dtype), None, None


class QuantSafeLoRALinear(nn.Module):
    """
    Wraps a frozen (possibly 4-bit/8-bit quantized) linear module.
      - Under no_grad (initial checkpoint forward): executes fast native base_module(x) kernel directly
        (unless step-1 integrity check detects a mismatch and sets _FORCE_DEQUANT_FORWARD=True).
      - Under grad (recompute + backward): runs QuantSafeFrozenLinearFn for quant-safe gradients.
      - If trainable=True: attaches fp32 LoRA parameters (lora_down / lora_up) resident on GPU.
    """

    def __init__(
        self,
        base_module: nn.Module,
        full_key: str,
        compute_dtype: torch.dtype,
        trainable: bool = False,
        rank: int = 32,
        alpha: float = 32.0,
        dropout: float = 0.0,
        lora_device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.base_module = base_module
        self.full_key = full_key
        self.compute_dtype = compute_dtype
        self.trainable = trainable
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(max(1, self.rank))
        self.dropout = nn.Dropout(p=dropout) if (trainable and dropout > 0.0) else None
        self._native_no_grad_ok = True

        self.out_features = getattr(base_module, "out_features", None)
        self.in_features = getattr(base_module, "in_features", None)

        if trainable:
            dev = lora_device if lora_device is not None else torch.device("cuda")
            out_features, in_features = _infer_linear_dims(base_module, dev)
            self.out_features = out_features
            self.in_features = in_features
            self.lora_down = nn.Parameter(torch.empty((self.rank, in_features), device=dev, dtype=torch.float32))
            self.lora_up = nn.Parameter(torch.zeros((out_features, self.rank), device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_down, a=math.sqrt(5))
        else:
            self.lora_down = None
            self.lora_up = None

    def load_from_state_dict_pair(
        self,
        w_down: torch.Tensor,
        w_up: torch.Tensor,
        src_alpha: Optional[float] = None,
    ) -> bool:
        """Loads existing LoRA weights when resuming training (requires matching rank & dims)."""
        if not self.trainable or self.lora_down is None or self.lora_up is None:
            return False
        if tuple(w_down.shape) != tuple(self.lora_down.shape) or tuple(w_up.shape) != tuple(self.lora_up.shape):
            return False
        with torch.no_grad():
            self.lora_down.copy_(w_down.to(device=self.lora_down.device, dtype=torch.float32))
            factor = 1.0
            if src_alpha is not None and self.alpha > 0:
                factor = float(src_alpha) / self.alpha
            self.lora_up.copy_(w_up.to(device=self.lora_up.device, dtype=torch.float32) * factor)
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        global _FORCE_DEQUANT_FORWARD

        if not torch.is_grad_enabled():
            base_out = None
            if self._native_no_grad_ok and not _FORCE_DEQUANT_FORWARD:
                try:
                    base_out = self.base_module(x)
                except Exception:
                    self._native_no_grad_ok = False
                    base_out = None

                # Step-1 integrity probe: verify native 4-bit forward matches our dequantized linear math
                ic = _ACTIVE_INTEGRITY_CHECK
                if base_out is not None and ic is not None and len(ic["dequant_errs"]) < 6:
                    x_c = x.to(dtype=self.compute_dtype)
                    w_chk, b_chk = _dequantize_linear_weight(self.base_module, x.device, self.compute_dtype, sample_x=x_c)
                    dq_out = F.linear(x_c, w_chk, b_chk)
                    diff_norm = float(torch.linalg.vector_norm((base_out.float() - dq_out.float())).item())
                    ref_norm = float(torch.linalg.vector_norm(base_out.float()).item()) + 1e-8
                    rel_err = diff_norm / ref_norm
                    w_raw = getattr(self.base_module, "weight", None)
                    layout = getattr(w_raw, "_layout_cls", getattr(w_raw, "layout_type", type(w_raw).__name__))
                    ic["dequant_errs"].append((self.full_key, rel_err, str(layout)))
                    if rel_err > 0.03:
                        _FORCE_DEQUANT_FORWARD = True
                        base_out = dq_out.to(dtype=x.dtype)
                    del w_chk, b_chk, dq_out

            if base_out is None:
                x_c = x.to(dtype=self.compute_dtype)
                t0 = _prof_start()
                w, b = _dequantize_linear_weight(self.base_module, x.device, self.compute_dtype, sample_x=x_c)
                _prof_stop("dequant", t0, count=1)
                _prof_inc("dequant_miss", 1)
                base_out = F.linear(x_c, w, b).to(dtype=x.dtype)
                del w, b
        else:
            base_out = QuantSafeFrozenLinearFn.apply(x, self.base_module, self.compute_dtype)

        if not self.trainable or self.lora_down is None or self.lora_up is None:
            return base_out

        lx = x.to(dtype=torch.float32)
        if self.dropout is not None and self.training:
            lx = self.dropout(lx)
        lora_out = F.linear(F.linear(lx, self.lora_down), self.lora_up) * self.scale
        return base_out + lora_out.to(dtype=base_out.dtype)


@torch.no_grad()
def _compute_lora_health_stats(lora_wrappers: List[QuantSafeLoRALinear]) -> str:
    """Computes exact Spectral (max singular value) and RMS norms across trained LoRA layers on CPU."""
    specs: List[float] = []
    rmss: List[float] = []
    for w in lora_wrappers:
        if w.lora_down is None or w.lora_up is None:
            continue
        A = w.lora_down.detach().float().cpu()  # [r, in]
        B = w.lora_up.detach().float().cpu()    # [out, r]
        s = abs(float(w.scale))
        if s == 0.0:
            specs.append(0.0)
            rmss.append(0.0)
            continue
        gb = B.T @ B
        ga = A @ A.T
        frob_sq = float(torch.sum(gb * ga).clamp_min(0.0).item())
        frob = s * math.sqrt(frob_sq)
        rms = frob / math.sqrt(float(B.shape[0] * A.shape[1]))
        rmss.append(rms)
        try:
            _, rb = torch.linalg.qr(B, mode="r")
            _, ra = torch.linalg.qr(A.T, mode="r")
            s1 = s * float(torch.linalg.svdvals(rb @ ra.T)[0].item())
        except Exception:
            s1 = 0.0
        specs.append(s1)

    if not specs:
        return "LoRA Health: n/a"
    max_spec = max(specs)
    mean_spec = sum(specs) / len(specs)
    mean_rms = sum(rmss) / len(rmss)
    if max_spec < 0.25:
        verdict = "UNDER-TRAINED (weights barely moved)"
    elif max_spec <= 2.2:
        verdict = "HEALTHY range"
    elif max_spec <= 4.0:
        verdict = "STRONG (check optimal strength around 0.6-0.9)"
    else:
        verdict = "OVER-COOKED (may burn at strength 1.0)"
    return (
        f"LoRA Health: Spectral max={max_spec:.3f}, mean={mean_spec:.3f} | "
        f"RMS mean={mean_rms:.5f} | Status: {verdict}"
    )


# =============================================================================
# Zero-Copy CPU Offload, VRAM Residency & Deterministic Gradient Checkpointing
# =============================================================================

def _has_trainable_lora(module: nn.Module) -> bool:
    return any(isinstance(m, QuantSafeLoRALinear) and m.trainable for m in module.modules())


def _move_module_base_only(module: nn.Module, device: torch.device, non_blocking: bool = False) -> None:
    """
    Moves frozen base weights/buffers to device using native module.to() (preserving QuantizedTensor
    and Params4bit subclasses) while leaving trainable lora_down / lora_up resident on GPU.
    """
    if not _has_trainable_lora(module):
        module.to(device=device, non_blocking=non_blocking)
        return

    for child in module.children():
        if isinstance(child, QuantSafeLoRALinear):
            child.base_module.to(device=device, non_blocking=non_blocking)
        else:
            _move_module_base_only(child, device, non_blocking=non_blocking)

    for p_name, p in list(module._parameters.items()):
        if p is None or p_name in ("lora_down", "lora_up"):
            continue
        if p.device != device:
            if type(p) is nn.Parameter:
                module._parameters[p_name] = nn.Parameter(
                    p.detach().to(device=device, non_blocking=non_blocking),
                    requires_grad=p.requires_grad,
                )
            else:
                module._parameters[p_name] = p.to(device=device)
    for b_name, b in list(module._buffers.items()):
        if b is None:
            continue
        if b.device != device:
            module._buffers[b_name] = b.to(device=device, non_blocking=non_blocking)


def _estimate_module_bytes(module: nn.Module) -> int:
    """Estimates frozen base storage size of a block in bytes (fallback if VRAM delta probe is zero)."""
    total = 0
    seen: Set[int] = set()
    for mod in module.modules():
        if isinstance(mod, QuantSafeLoRALinear):
            continue
        for p_name, p in mod._parameters.items():
            if p is None or p_name in ("lora_down", "lora_up") or id(p) in seen:
                continue
            seen.add(id(p))
            qdata = getattr(p, "_qdata", None)
            if isinstance(qdata, torch.Tensor):
                total += qdata.numel() * qdata.element_size()
            else:
                total += p.numel() * p.element_size()
        for b in mod._buffers.values():
            if b is None or id(b) in seen:
                continue
            seen.add(id(b))
            total += b.numel() * b.element_size()
    return total


def _estimate_block_dequant_cache_mb(block: nn.Module, compute_dtype: torch.dtype) -> float:
    """Computes exact transient VRAM needed to cache one block's dequantized dense linear weights."""
    elem_bytes = 2 if compute_dtype in (torch.float16, torch.bfloat16) else 4
    total_bytes = 0
    for mod in block.modules():
        if isinstance(mod, QuantSafeLoRALinear):
            if isinstance(mod.out_features, int) and isinstance(mod.in_features, int):
                total_bytes += mod.out_features * mod.in_features * elem_bytes
            else:
                w = getattr(mod.base_module, "weight", None)
                if isinstance(w, torch.Tensor):
                    mult = 1 if (w.is_floating_point() and w.element_size() >= 2) else 4
                    total_bytes += w.numel() * max(elem_bytes, w.element_size() * mult)
    return total_bytes / (1024.0 * 1024.0)


def _probe_block_vram_mb(block: nn.Module, gpu_device: torch.device, cpu_device: torch.device) -> float:
    """Measures the real GPU VRAM footprint of a single transformer block in MB."""
    if gpu_device.type != "cuda":
        return _estimate_module_bytes(block) / (1024.0 * 1024.0)

    _move_module_base_only(block, cpu_device)
    torch.cuda.synchronize(gpu_device)
    mem_before = torch.cuda.memory_allocated(gpu_device)
    _move_module_base_only(block, gpu_device)
    torch.cuda.synchronize(gpu_device)
    mem_after = torch.cuda.memory_allocated(gpu_device)
    _move_module_base_only(block, cpu_device)
    delta_mb = (mem_after - mem_before) / (1024.0 * 1024.0)
    if delta_mb > 1.0:
        return float(delta_mb)
    return max(1.0, _estimate_module_bytes(block) / (1024.0 * 1024.0))


class ZeroCopyBlockOffloader:
    """
    Keeps frozen master weights on CPU RAM and eliminates GPU->CPU copy traffic:
      - load_to_gpu(): copies master CPU tensors -> GPU.
      - offload_to_cpu(): O(1) pointer rebind back to existing master CPU tensors (0 bytes GPU->CPU copy).
    Leaves trainable lora_down / lora_up parameters untouched on GPU.
    """

    def __init__(self, block: nn.Module, gpu_device: torch.device):
        self.gpu_device = gpu_device
        self.param_entries: List[Tuple[nn.Module, str, nn.Parameter]] = []
        self.buf_entries: List[Tuple[nn.Module, str, torch.Tensor]] = []
        self.attr_entries: List[Tuple[nn.Module, str, torch.Tensor]] = []
        self._on_gpu = False
        self._capture(block)

    def _capture(self, mod: nn.Module) -> None:
        if isinstance(mod, QuantSafeLoRALinear):
            self._capture(mod.base_module)
            return

        for p_name, p in list(mod._parameters.items()):
            if p is None or p_name in ("lora_down", "lora_up"):
                continue
            self.param_entries.append((mod, p_name, p))

        for b_name, b in list(mod._buffers.items()):
            if b is None:
                continue
            self.buf_entries.append((mod, b_name, b))

        for k, v in list(mod.__dict__.items()):
            if k.startswith("_") or k in ("lora_down", "lora_up"):
                continue
            if isinstance(v, torch.Tensor) and k not in mod._parameters and k not in mod._buffers:
                self.attr_entries.append((mod, k, v))

        for child in mod.children():
            self._capture(child)

    def load_to_gpu(self) -> None:
        if self._on_gpu:
            return
        t0 = _prof_start()
        dev = self.gpu_device
        for mod, p_name, cpu_p in self.param_entries:
            if type(cpu_p) is nn.Parameter:
                mod._parameters[p_name] = nn.Parameter(cpu_p.detach().to(device=dev), requires_grad=False)
            else:
                mod._parameters[p_name] = cpu_p.to(device=dev)
        for mod, b_name, cpu_b in self.buf_entries:
            mod._buffers[b_name] = cpu_b.to(device=dev)
        for mod, a_name, cpu_t in self.attr_entries:
            setattr(mod, a_name, cpu_t.to(device=dev))
        self._on_gpu = True
        _prof_stop("swap_gpu", t0, count=1)

    def offload_to_cpu(self) -> None:
        if not self._on_gpu:
            return
        # Instant pointer rebind back to original frozen CPU storage (zero PCIe GPU->CPU copy)
        for mod, p_name, cpu_p in self.param_entries:
            mod._parameters[p_name] = cpu_p
        for mod, b_name, cpu_b in self.buf_entries:
            mod._buffers[b_name] = cpu_b
        for mod, a_name, cpu_t in self.attr_entries:
            setattr(mod, a_name, cpu_t)
        self._on_gpu = False


def _flatten_call_args(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[Tuple[str, ...], int, List[Any]]:
    kw_keys = tuple(kwargs.keys())
    flat = list(args) + [kwargs[k] for k in kw_keys]
    return kw_keys, len(args), flat


def _unflatten_call_args(
    flat: Tuple[Any, ...],
    kw_keys: Tuple[str, ...],
    num_pos: int,
) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    args = tuple(flat[:num_pos])
    kwargs = {k: flat[num_pos + i] for i, k in enumerate(kw_keys)}
    return args, kwargs


class SwappedCheckpointFn(torch.autograd.Function):
    """
    Deterministic gradient checkpointing with:
      - In-place mutation shield (clones float inputs before no_grad forward so saved_tensors stay intact).
      - Zero-copy CPU<->GPU block swapping.
      - Optional per-block dequantization cache during recompute + backward.
      - Step-1 recompute integrity verification (catches any forward/backward divergence immediately).
    """

    @staticmethod
    def forward(ctx, wrapper, grad_anchor, kw_keys, num_pos, *flat_args):
        ctx.wrapper = wrapper
        ctx.kw_keys = kw_keys
        ctx.num_pos = num_pos
        ctx.total_flat = len(flat_args)

        tensor_positions: List[int] = []
        tensors_to_save: List[torch.Tensor] = []
        non_tensors: Dict[int, Any] = {}
        for idx, val in enumerate(flat_args):
            if isinstance(val, torch.Tensor):
                tensor_positions.append(idx)
                tensors_to_save.append(val)
            else:
                non_tensors[idx] = val

        ctx.tensor_positions = tensor_positions
        ctx.non_tensors = non_tensors
        ctx.save_for_backward(*tensors_to_save)

        ctx.had_cuda = wrapper.gpu_device.type == "cuda" and torch.cuda.is_available()
        ctx.cpu_rng = torch.get_rng_state()
        ctx.cuda_rng = torch.cuda.get_rng_state(wrapper.gpu_device) if ctx.had_cuda else None
        ctx.fwd_out_ref = None

        # Clone floating-point inputs before calling block under no_grad so in-place ops (e.g. x += ...)
        # inside the transformer block can NEVER silently corrupt ctx.saved_tensors.
        safe_flat_args = tuple(
            val.detach().clone() if (isinstance(val, torch.Tensor) and val.is_floating_point()) else val
            for val in flat_args
        )
        args, kwargs = _unflatten_call_args(safe_flat_args, kw_keys, num_pos)

        t_fwd = _prof_start()
        wrapper._to_gpu()
        try:
            with torch.no_grad():
                out = wrapper.block(*args, **kwargs)
        finally:
            wrapper._to_cpu()
            _prof_stop("grad_fwd", t_fwd, count=1)

        # Step-1 integrity telemetry: detect in-place input mutation & snapshot forward output for backward comparison
        ic = _ACTIVE_INTEGRITY_CHECK
        if ic is not None:
            for orig_v, safe_v in zip(flat_args, safe_flat_args):
                if isinstance(orig_v, torch.Tensor) and orig_v.is_floating_point():
                    if not torch.equal(orig_v, safe_v):
                        ic["inplace_blocks"].append(wrapper.block_idx)
                    break
            prim_out = _extract_primary_tensor(out)
            if prim_out is not None:
                ctx.fwd_out_ref = prim_out.detach().float().cpu()

        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        global _ACTIVE_DEQUANT_CACHE

        wrapper = ctx.wrapper
        saved_tensors = ctx.saved_tensors
        needs_grad = ctx.needs_input_grad  # indices 0..3 are wrapper, grad_anchor, kw_keys, num_pos

        flat_args: List[Any] = [None] * ctx.total_flat
        for idx, val in ctx.non_tensors.items():
            flat_args[idx] = val

        detached_grad_inputs: Dict[int, torch.Tensor] = {}
        for pos, t in zip(ctx.tensor_positions, saved_tensors):
            dt = t.detach().clone()
            if dt.is_floating_point() and needs_grad[4 + pos]:
                dt.requires_grad_(True)
                detached_grad_inputs[pos] = dt
            flat_args[pos] = dt

        args, kwargs = _unflatten_call_args(tuple(flat_args), ctx.kw_keys, ctx.num_pos)

        cpu_rng_cur = torch.get_rng_state()
        cuda_rng_cur = torch.cuda.get_rng_state(wrapper.gpu_device) if ctx.had_cuda else None
        torch.set_rng_state(ctx.cpu_rng)
        if ctx.had_cuda and ctx.cuda_rng is not None:
            torch.cuda.set_rng_state(ctx.cuda_rng, wrapper.gpu_device)

        prev_cache = _ACTIVE_DEQUANT_CACHE
        block_cache: Optional[Dict[int, Tuple[torch.Tensor, Optional[torch.Tensor]]]] = (
            {} if wrapper.enable_dequant_cache else None
        )
        _ACTIVE_DEQUANT_CACHE = block_cache

        wrapper._to_gpu()
        try:
            with torch.inference_mode(False), torch.enable_grad():
                t_rec = _prof_start()
                out = wrapper.block(*args, **kwargs)
                _prof_stop("bwd_recompute", t_rec, count=1)

                # Step-1 integrity verification: check that recomputed block output matches forward output
                ic = _ACTIVE_INTEGRITY_CHECK
                if ic is not None and ctx.fwd_out_ref is not None:
                    prim_rec = _extract_primary_tensor(out)
                    if prim_rec is not None:
                        with torch.no_grad():
                            rec_cpu = prim_rec.detach().float().cpu()
                            diff = float(torch.linalg.vector_norm(rec_cpu - ctx.fwd_out_ref).item())
                            ref_n = float(torch.linalg.vector_norm(ctx.fwd_out_ref).item()) + 1e-8
                            ic["recompute_errs"].append((wrapper.block_idx, diff / ref_n))
                            del rec_cpu
                    ctx.fwd_out_ref = None

                out_tuple = out if isinstance(out, tuple) else (out,)
                valid_outs = []
                valid_grads = []
                for o, g in zip(out_tuple, grad_outputs):
                    if isinstance(o, torch.Tensor) and o.requires_grad and g is not None:
                        valid_outs.append(o)
                        valid_grads.append(g)
                if valid_outs:
                    t_bg = _prof_start()
                    torch.autograd.backward(valid_outs, valid_grads)
                    _prof_stop("bwd_grad", t_bg, count=1)
        finally:
            if block_cache is not None:
                block_cache.clear()
            _ACTIVE_DEQUANT_CACHE = prev_cache
            wrapper._to_cpu()
            torch.set_rng_state(cpu_rng_cur)
            if ctx.had_cuda and cuda_rng_cur is not None:
                torch.cuda.set_rng_state(cuda_rng_cur, wrapper.gpu_device)

        grads: List[Optional[torch.Tensor]] = [None, None, None, None]
        for idx in range(ctx.total_flat):
            dt = detached_grad_inputs.get(idx)
            grads.append(dt.grad if dt is not None else None)
        return tuple(grads)


class SwappedBlockWrapper(nn.Module):
    """
    Controls execution mode of each transformer block:
      - 'prefix': Frozen block before min_train_block -> runs under torch.no_grad() on fast kernels.
      - 'train':  Trainable block -> SwappedCheckpointFn, optionally swapped (base weights only).
      - 'tail':   Frozen block at/after min_train_block -> SwappedCheckpointFn, optionally swapped.
    """

    def __init__(
        self,
        block: nn.Module,
        block_idx: int,
        role: str,
        is_first_grad_block: bool,
        swap_to_cpu: bool,
        enable_dequant_cache: bool,
        gpu_device: torch.device,
        cpu_device: torch.device,
    ):
        super().__init__()
        self.block = block
        self.block_idx = int(block_idx)
        self.role = role
        self.is_first_grad_block = is_first_grad_block
        self.swap_to_cpu = swap_to_cpu
        self.enable_dequant_cache = enable_dequant_cache
        self.gpu_device = gpu_device
        self.cpu_device = cpu_device
        self.offloader = ZeroCopyBlockOffloader(block, gpu_device) if swap_to_cpu else None

    def _to_gpu(self) -> None:
        if self.offloader is not None:
            self.offloader.load_to_gpu()

    def _to_cpu(self) -> None:
        if self.offloader is not None:
            self.offloader.offload_to_cpu()

    def forward(self, *args, **kwargs):
        if self.role == "prefix":
            prev_in_training = getattr(mm, "in_training", False)
            if hasattr(mm, "in_training"):
                mm.in_training = False
            t_pf = _prof_start()
            try:
                with torch.no_grad():
                    self._to_gpu()
                    try:
                        return self.block(*args, **kwargs)
                    finally:
                        self._to_cpu()
            finally:
                _prof_stop("prefix_fwd", t_pf, count=1)
                if hasattr(mm, "in_training"):
                    mm.in_training = prev_in_training

        kw_keys, num_pos, flat_args = _flatten_call_args(args, kwargs)
        grad_anchor = (
            torch.zeros((), device=self.gpu_device, dtype=torch.float32, requires_grad=True)
            if self.is_first_grad_block
            else None
        )
        return SwappedCheckpointFn.apply(self, grad_anchor, kw_keys, num_pos, *flat_args)


# =============================================================================
# Lightweight Pure-PyTorch Adafactor (Zero External Dependencies)
# =============================================================================

class SimpleAdafactor(torch.optim.Optimizer):
    """Memory-efficient factored second-moment optimizer for low-VRAM LoRA training."""

    def __init__(self, params, lr: float = 1e-4, beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.01):
        defaults = dict(lr=lr, beta2=beta2, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta2 = group["beta2"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    if p.ndim >= 2:
                        state["v_row"] = torch.zeros(p.shape[0], device=p.device, dtype=torch.float32)
                        state["v_col"] = torch.zeros(p.shape[1], device=p.device, dtype=torch.float32)
                    else:
                        state["v"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1
                bc2 = 1.0 - (beta2 ** state["step"])
                g2 = grad * grad + eps

                if p.ndim >= 2:
                    v_row = state["v_row"]
                    v_col = state["v_col"]
                    v_row.mul_(beta2).add_(g2.mean(dim=-1), alpha=1.0 - beta2)
                    v_col.mul_(beta2).add_(g2.mean(dim=-2), alpha=1.0 - beta2)
                    r_factor = (v_row / bc2).clamp_min(eps)
                    c_factor = (v_col / bc2).clamp_min(eps)
                    mean_r = r_factor.mean().clamp_min(eps)
                    denom = torch.sqrt(torch.outer(r_factor / mean_r, c_factor)).clamp_min(eps)
                    update = grad / denom
                else:
                    v = state["v"]
                    v.mul_(beta2).add_(g2, alpha=1.0 - beta2)
                    update = grad / torch.sqrt(v / bc2).clamp_min(eps)

                rms = torch.sqrt(torch.mean(update * update)).item()
                if rms > 1.0:
                    update.div_(rms)
                p.add_(update.to(dtype=p.dtype), alpha=-lr)

        return loss


# =============================================================================
# Dataset Loading & Preprocessing
# =============================================================================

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


def scan_dataset_folder(dataset_dir: str, default_caption: str) -> List[Tuple[str, str]]:
    """Collects (image_path, caption_text) pairs from dataset_dir."""
    if not dataset_dir or not os.path.isdir(dataset_dir):
        raise ValueError(f"Dataset directory does not exist: {dataset_dir}")

    items: List[Tuple[str, str]] = []
    for fname in sorted(os.listdir(dataset_dir)):
        ext = os.path.splitext(fname)[1].lower()
        if ext not in IMAGE_EXTENSIONS:
            continue
        img_path = os.path.join(dataset_dir, fname)
        txt_path = os.path.splitext(img_path)[0] + ".txt"
        caption = default_caption.strip()
        if os.path.isfile(txt_path):
            try:
                with open(txt_path, "r", encoding="utf-8") as f:
                    txt = f.read().strip()
                    if txt:
                        caption = txt
            except Exception:
                pass
        items.append((img_path, caption))

    if not items:
        raise ValueError(f"No valid images found in dataset directory: {dataset_dir}")
    return items


# =============================================================================
# ComfyUI Conditioning & Model Forward Helpers
# =============================================================================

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


def _sample_flow_sigma(
    batch_size: int,
    device: torch.device,
    timestep_shift: float,
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
) -> torch.Tensor:
    """Logit-normal timestep sampling with optional Flow Matching shift."""
    u = torch.sigmoid(torch.randn((batch_size,), device=device, dtype=torch.float32) * logit_std + logit_mean)
    if timestep_shift > 0.0 and abs(timestep_shift - 1.0) > 1e-4:
        u = (timestep_shift * u) / (1.0 + (timestep_shift - 1.0) * u)
    return u.clamp(0.02, 0.98)


def _index_resume_lora(resume_lora: Optional[Dict[str, torch.Tensor]]) -> Dict[str, Dict[str, Any]]:
    """Indexes existing LoRA weights (supports both Kohya lora_down/up and PEFT lora_A/B keys)."""
    pairs: Dict[str, Dict[str, Any]] = {}
    if not resume_lora:
        return pairs
    for rk, rv in resume_lora.items():
        if not isinstance(rv, torch.Tensor):
            continue
        if rk.endswith(".lora_down.weight"):
            pairs.setdefault(rk[: -len(".lora_down.weight")], {})["down"] = rv
        elif rk.endswith(".lora_up.weight"):
            pairs.setdefault(rk[: -len(".lora_up.weight")], {})["up"] = rv
        elif rk.endswith(".lora_A.weight"):
            pairs.setdefault(rk[: -len(".lora_A.weight")], {})["down"] = rv
        elif rk.endswith(".lora_B.weight"):
            pairs.setdefault(rk[: -len(".lora_B.weight")], {})["up"] = rv
        elif rk.endswith(".alpha"):
            pairs.setdefault(rk[: -len(".alpha")], {})["alpha"] = float(rv.item())
    return pairs


# =============================================================================
# Main ComfyUI Node: Trolljump Targeted LoRA Trainer
# =============================================================================

class LoRA_Targeted_Trainer:
    DESCRIPTION = (
        "Targeted low-VRAM LoRA trainer for DiT models (Krea 2, ZIT, FLUX), including 4-bit/8-bit quantized checkpoints.\n"
        "Trains only the selected transformer block window (e.g. '9-14' or '8-13') while skipping gradients for earlier blocks.\n\n"
        "Quick Parameter Guide:\n"
        "- target_blocks: Block indices/ranges to train ('9-14', '8-13', '19-24', or 'all').\n"
        "- start_step & end_step: Virtual step counter for cascading multiple trainer nodes (connect lora -> resume_lora and end_step -> start_step).\n"
        "- learning_rate: Set 0.0 for resume-aware Auto-LR (computes safe LR from trained layer share, total step horizon start_step+steps, rank/alpha, accum & resume state). Set >0 for manual LR.\n"
        "- lr_scheduler: constant_with_warmup (steady), cosine (decays over global steps), inverse_sqrt (schedule-free monotonic decay ideal for cascading).\n"
        "- grad_accum: Virtual batch size via gradient accumulation (1=fastest, 2-4=smoother updates at 0 extra VRAM).\n"
        "- timestep_shift: Flow Matching noise focus. 1.0=balanced, 1.5-2.0=faces/identity, 2.5-3.0=coarse structure/pose at 1024px+.\n"
        "- use_vram_cache: Uses free GPU headroom for per-block dequantization cache (2x fewer 4-bit unpacks) and extra GPU-resident blocks. Turn Off for strict ~4GB VRAM."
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
                        "tooltip": "Folder with training images (.png/.jpg/.webp). Optional matching .txt files override default_caption.",
                    },
                ),
                "default_caption": (
                    "STRING",
                    {
                        "default": "portrait photo of ohwx woman",
                        "multiline": False,
                        "tooltip": "Fallback caption used for images without a sidecar .txt file.",
                    },
                ),
                "target_blocks": (
                    "STRING",
                    {
                        "default": "8-13",
                        "multiline": False,
                        "tooltip": "Transformer blocks to train: e.g. '9-14', '10-15', '8-13', '19-24', or 'all'. Earlier blocks run in no_grad.",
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
                        "tooltip": "LoRA rank (capacity). For narrow 6-block windows, r=32 gives high fidelity while keeping files compact.",
                    },
                ),
                "alpha": (
                    "FLOAT",
                    {
                        "default": 32.0,
                        "min": 1.0,
                        "max": 128.0,
                        "step": 1.0,
                        "tooltip": "LoRA scaling numerator (effective scale = alpha / rank). Keep equal to rank (or half rank) for standard behavior.",
                    },
                ),
                "start_step": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 1000000,
                        "step": 1,
                        "tooltip": "Virtual starting step index (0 for a fresh run). Connect previous trainer's end_step output here to cascade nodes cleanly (continues sample order, RNG, Auto-LR horizon, LR schedule, and step numbering).",
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 500,
                        "min": 10,
                        "max": 20000,
                        "step": 10,
                        "tooltip": "Number of optimizer steps to run in THIS node (end_step = start_step + steps).",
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
                        "tooltip": "0.0 = Resume-aware Auto-LR (scales safely from trained layer count, total horizon start_step+steps, rank/alpha, grad_accum & resume state). Set >0 for manual LR.",
                    },
                ),
                "lr_scheduler": (
                    ["constant_with_warmup", "cosine", "inverse_sqrt"],
                    {
                        "default": "constant_with_warmup",
                        "tooltip": "constant_with_warmup = steady LR (Auto-LR damps smoothly on resume); cosine = decays over global steps; inverse_sqrt = schedule-free monotonic decay ideal for cascading nodes.",
                    },
                ),
                "optimizer": (
                    ["AdamW", "Adafactor", "AdamW8bit"],
                    {
                        "default": "AdamW",
                        "tooltip": "AdamW = most accurate (small footprint on 6 blocks); Adafactor = lower VRAM, no extra deps; AdamW8bit = requires bitsandbytes.",
                    },
                ),
                "resolution": (
                    [512, 768, 1024, 1280, 1536],
                    {
                        "default": 1024,
                        "tooltip": "Target aspect-preserving pixel area (rounded to multiples of 32). 1280/1536 need more VRAM & time; disable use_vram_cache on 8GB cards if needed.",
                    },
                ),
                "grad_accum": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 16,
                        "step": 1,
                        "tooltip": "Gradient accumulation (virtual batch size). Averages N images before each weight update at 0 extra VRAM; each step takes N times longer.",
                    },
                ),
                "timestep_shift": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 0.5,
                        "max": 6.0,
                        "step": 0.1,
                        "tooltip": "Flow Matching noise-level bias. 1.0=balanced; 1.5-2.0=faces/identity detail; 2.5-3.0=higher noise (coarse structure/pose at 1024px+).",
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
                        "tooltip": "Uses free VRAM headroom for per-block dequantization cache (halves 4-bit unpacks) and extra GPU-resident blocks. Turn Off for strict ~4GB VRAM.",
                    },
                ),
                "flip_augment": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Doubles dataset with horizontal flips. Enable for general styles/faces; keep Off if subject has asymmetric marks/text.",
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

    @_disable_inference_mode
    def train(
        self,
        model,
        clip,
        vae,
        dataset_dir: str,
        default_caption: str,
        target_blocks: str,
        target_submodules: str,
        rank: int,
        alpha: float,
        start_step: int,
        steps: int,
        learning_rate: float,
        lr_scheduler: str,
        optimizer: str,
        resolution: int,
        grad_accum: int,
        timestep_shift: float,
        offload_mode: str,
        use_vram_cache: bool,
        flip_augment: bool,
        seed: int,
        save_dtype: str,
        resume_lora: Optional[Dict[str, torch.Tensor]] = None,
    ):
        global _ACTIVE_DEQUANT_CACHE, _ACTIVE_PROFILER, _ACTIVE_INTEGRITY_CHECK, _FORCE_DEQUANT_FORWARD

        t_start = time.time()
        log_lines: List[str] = []

        def _log(msg: str):
            for line in msg.splitlines():
                print(f"[Trolljump Trainer] {line}")
                log_lines.append(line)

        start_step = max(0, int(start_step))
        steps = max(1, int(steps))
        end_step = start_step + steps
        _FORCE_DEQUANT_FORWARD = False

        # Seed initialization deterministically with base seed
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
        dataset_items = scan_dataset_folder(dataset_dir, default_caption)
        _log(f"Dataset: {len(dataset_items)} images from '{dataset_dir}' | Res: {resolution} | Flip: {flip_augment}")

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
                        "latent": _clone_if_inference(lat.detach().to(device=cpu_device, dtype=torch.bfloat16)),
                        "caption": caption,
                        "name": os.path.basename(img_path) + ("_flip" if do_flip else ""),
                    })
                    del px, lat

        # Unload VAE completely before loading CLIP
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
                    _clone_if_inference(_move_cond_value(c_meta, cpu_device, torch.bfloat16))
                    if isinstance(c_meta, dict)
                    else {}
                )
                caption_cache[cap] = (
                    _clone_if_inference(c_tensor.detach().to(device=cpu_device, dtype=torch.bfloat16)),
                    cpu_meta,
                )
                del tokens, cond_list

        # Unload CLIP completely -> VRAM is now free for the diffusion model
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
            f"and {len(unique_captions)} unique captions in CPU RAM."
        )
        _log(
            f"Sample0 caption: '{cap0_preview}' | cond={tuple(cond0_t.shape)}, meta_keys={sorted(cond0_meta.keys())}"
        )
        del lat0

        # ---------------------------------------------------------------------
        # Phase 2: Inspect Architecture, Inject QuantSafe LoRA & Block Swap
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
            1 for _, _, sn, _ in _collect_linear_targets(primary_blocks[min_train_idx])
            if match_submodule_filter(sn, "attn + mlp (no mod)")
        )
        full_model_ref_layers = max(1, sample_targets_per_block * total_blocks)

        replaced_linears: List[Tuple[nn.Module, str, nn.Module]] = []
        original_blocks: List[nn.Module] = list(primary_blocks)
        lora_wrappers: List[QuantSafeLoRALinear] = []
        rope_restores: List[Tuple[Any, str, Any]] = []
        resumed_count = 0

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

        resume_pairs = _index_resume_lora(resume_lora)
        profiler = _StepProfiler(gpu_device)

        try:
            # 2A: Wrap linear-like layers in blocks [min_train_idx .. total_blocks - 1]
            # (blocks 0..min_train_idx-1 run under torch.no_grad() and remain untouched)
            matched_class_names: Set[str] = set()
            for b_idx in range(min_train_idx, total_blocks):
                block = primary_blocks[b_idx]
                is_train_block = b_idx in train_block_indices
                block_prefix = f"diffusion_model.{primary_list_name}.{b_idx}"

                targets = _collect_linear_targets(block)
                for parent_mod, leaf_name, sub_name, orig_lin in targets:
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
                    if enable_lora and full_key in resume_pairs:
                        rp = resume_pairs[full_key]
                        if "down" in rp and "up" in rp:
                            if wrapper.load_from_state_dict_pair(rp["down"], rp["up"], rp.get("alpha")):
                                resumed_count += 1

                    setattr(parent_mod, leaf_name, wrapper)
                    replaced_linears.append((parent_mod, leaf_name, orig_lin))
                    if enable_lora:
                        lora_wrappers.append(wrapper)
                        matched_class_names.add(type(orig_lin).__name__)

            if not lora_wrappers:
                dump_str = _format_module_dump(primary_blocks[min_train_idx], limit=40)
                _log(f"Block[{min_train_idx}] module dump:\n{dump_str}")
                raise RuntimeError(
                    f"No trainable Linear layers matched target_blocks='{target_blocks}' & "
                    f"target_submodules='{target_submodules}'. Check console for Block[{min_train_idx}] module dump."
                )

            # 2B: Wrap quantized linear layers inside output heads (backward crosses them first)
            head_wrapped = 0
            for child_name, child_mod in diffusion_model.named_children():
                if child_name == primary_list_name:
                    continue
                if any(tok in child_name.lower() for tok in ("final", "last", "out", "head", "unpatch")):
                    for parent_mod, leaf_name, sub_name, orig_lin in _collect_linear_targets(child_mod):
                        if _is_quantized_linear(orig_lin):
                            wrapper = QuantSafeLoRALinear(
                                base_module=orig_lin,
                                full_key=f"diffusion_model.{child_name}.{sub_name}",
                                compute_dtype=compute_dtype,
                                trainable=False,
                            )
                            setattr(parent_mod, leaf_name, wrapper)
                            replaced_linears.append((parent_mod, leaf_name, orig_lin))
                            head_wrapped += 1

            total_lora_params = sum(w.lora_down.numel() + w.lora_up.numel() for w in lora_wrappers)
            _log(
                f"Matched classes: {sorted(matched_class_names)} | Injected {len(lora_wrappers)} trainable LoRA layers "
                f"({total_lora_params / 1e6:.2f}M params, r={rank}, alpha={alpha})"
                + (f" | Head quant bridges: {head_wrapped}" if head_wrapped > 0 else "")
                + (f" | Resumed: {resumed_count}" if resumed_count > 0 else "")
            )

            # 2C: Sanitize any inference-mode standard tensors and move non-block modules to GPU
            de_inf_cnt = _de_inference_standard_tensors(diffusion_model)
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

                _move_module_base_only(primary_blocks[b_idx], cpu_device if swap_flags[b_idx] else gpu_device)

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
                    _probe_block_vram_mb(primary_blocks[all_candidates[0]], gpu_device, cpu_device)
                    if all_candidates
                    else 0.0
                )
                one_swap_reserve = block_mb * 1.15 if all_candidates else 0.0
                headroom_mb = free_now_mb - opt_mb - act_mb - safety_reserve_mb - one_swap_reserve

                # Priority 1: Reserve per-block dequantization cache (eliminates 50% of 4-bit unpacks in backward)
                dequant_block_mb = _estimate_block_dequant_cache_mb(primary_blocks[min_train_idx], compute_dtype)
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
                            _move_module_base_only(primary_blocks[b_idx], gpu_device)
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
            ck_reg = _ensure_comfy_kitchen_rope_autograd()
            rope_restores = _patch_comfy_kitchen_rope()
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

            # Resolve resume-aware Auto-LR (when learning_rate == 0.0) or manual LR
            if learning_rate <= 0.0:
                effective_lr, auto_lr_desc = compute_auto_learning_rate(
                    num_trained_layers=len(lora_wrappers),
                    full_model_ref_layers=full_model_ref_layers,
                    start_step=start_step,
                    steps=steps,
                    rank=rank,
                    alpha=alpha,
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

            warmup_steps = max(3, min(50, int(end_step * 0.05)))
            resume_stabilize_steps = min(5, max(1, steps // 10)) if is_resumed_run else 0

            def _lr_lambda(cur_local_step: int) -> float:
                # Global 0-based virtual step index for seamless cascading across nodes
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
                        progress = float(g_step - warmup_steps) / float(max(1, end_step - warmup_steps))
                        base_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
                else:
                    # constant_with_warmup
                    if g_step < warmup_steps:
                        base_mult = float(g_step + 1) / float(max(1, warmup_steps))
                    else:
                        base_mult = 1.0

                # Short 5-step micro-ramp when resuming with fresh optimizer moments to avoid step-1 shock
                if resume_stabilize_steps > 0 and cur_local_step < resume_stabilize_steps:
                    ramp = float(cur_local_step + 1) / float(resume_stabilize_steps)
                    return base_mult * ramp
                return base_mult

            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

            # Advance noise RNG cleanly with start_step so cascaded nodes never repeat identical noise/sigmas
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

            _log(
                f"Phase 3/3: Training {steps} steps (virtual {start_step + 1}..{end_step}) | "
                f"Sampling: {type(model_sampling).__name__} (flow_const={is_flow_const}, "
                f"sigma=[{sigma_min_val:.3f}, {sigma_max_val:.3f}]) | Opt: {opt_name_used} | "
                f"LR: {effective_lr:.2e} ({lr_scheduler}) | Accum: {grad_accum} | "
                f"Shift: {timestep_shift:.1f} | Offload: {offload_mode}"
            )

            pbar = comfy.utils.ProgressBar(steps)
            ema_loss: Optional[float] = None
            num_samples = len(cached_samples)
            cur_epoch_idx = -1
            cur_epoch_order: List[int] = []
            warned_cond_once = False

            opt.zero_grad(set_to_none=True)
            _ACTIVE_PROFILER = profiler
            t_loop_start = time.time()

            for local_step in range(1, steps + 1):
                mm.throw_exception_if_processing_interrupted()
                global_step = start_step + local_step

                # Micro-profile local steps 1 (cold) and 2 (steady-state); zero overhead on steps 3..N
                profile_this_step = (local_step <= 2)
                profiler.begin_step(profile_this_step)
                t_step_wall = profiler.start() if profile_this_step else 0.0

                step_loss_val = 0.0
                last_sigma_val = 0.0

                for accum_i in range(grad_accum):
                    # Activate one-time integrity check on local_step == 1, accum_i == 0
                    run_integrity = (local_step == 1 and accum_i == 0)
                    if run_integrity:
                        _ACTIVE_INTEGRITY_CHECK = {
                            "dequant_errs": [],
                            "recompute_errs": [],
                            "inplace_blocks": [],
                        }
                    else:
                        _ACTIVE_INTEGRITY_CHECK = None

                    t_prep = profiler.start()
                    # Deterministic global-indexed epoch shuffle -> seamless continuity across cascaded nodes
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
                        sigma = _sample_flow_sigma(x0.shape[0], gpu_device, timestep_shift)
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

                        # Sign-invariant exact float32 velocity/epsilon loss via native calculate_denoised
                        denoised_f32 = orig_calc_denoised(sigma, model_pred.float(), x_t_f32)
                        sigma_view = sigma.view(-1, *([1] * (x0.ndim - 1))).clamp_min(1e-3)
                        err = (denoised_f32 - x0) / sigma_view
                        loss = torch.mean(err * err)

                        if profile_this_step:
                            profiler._sync()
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

                    # Report Step-1 Integrity Check (dequant accuracy, in-place mutation shield, recompute fidelity)
                    if run_integrity and _ACTIVE_INTEGRITY_CHECK is not None:
                        ic = _ACTIVE_INTEGRITY_CHECK
                        _ACTIVE_INTEGRITY_CHECK = None
                        dq_errs = ic["dequant_errs"]
                        rec_errs = ic["recompute_errs"]
                        inp_blks = ic["inplace_blocks"]

                        dq_summary = "n/a"
                        if dq_errs:
                            max_dq = max(e[1] for e in dq_errs)
                            worst_dq = max(dq_errs, key=lambda e: e[1])
                            dq_summary = f"max={max_dq:.4f} ({worst_dq[2]})"
                        rec_summary = "n/a"
                        if rec_errs:
                            max_rec = max(e[1] for e in rec_errs)
                            worst_rec = max(rec_errs, key=lambda e: e[1])
                            rec_summary = f"max={max_rec:.4f} (block {worst_rec[0]})"

                        _log(
                            f"Step {global_step} integrity: dequant_err={dq_summary} | "
                            f"recompute_err={rec_summary} | inplace_shielded={len(inp_blks)} blocks"
                            + (" | FALLBACK: forced dequant forward" if _FORCE_DEQUANT_FORWARD else "")
                        )
                        if inp_blks:
                            _log(
                                f"  |- Shield prevented in-place tensor corruption in {len(inp_blks)} blocks "
                                f"(e.g. {inp_blks[:6]})."
                            )
                        if dq_errs and max(e[1] for e in dq_errs) > 0.05:
                            _log(
                                f"  |- WARNING: High dequant_err ({worst_dq[1]:.4f} on {worst_dq[0]}, "
                                f"layout={worst_dq[2]}). Quantized linear dequantization differs from native forward!"
                            )
                        if rec_errs and max(e[1] for e in rec_errs) > 0.05:
                            _log(
                                f"  |- WARNING: High recompute_err ({worst_rec[1]:.4f} on block {worst_rec[0]}). "
                                f"Forward and backward recompute diverged!"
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

                if profile_this_step:
                    profiler._sync()
                    step_wall_sec = time.perf_counter() - t_step_wall
                    label = "cold" if local_step == 1 else "steady"
                    _log(profiler.format_report(global_step, step_wall_sec, label))
                    profiler.enabled = False

                ema_loss = step_loss_val if ema_loss is None else (0.95 * ema_loss + 0.05 * step_loss_val)
                pbar.update(1)

                if local_step == 1 or local_step % max(1, min(25, steps // 10)) == 0 or local_step == steps:
                    elapsed = time.time() - t_loop_start
                    sec_per_step = elapsed / local_step
                    vram_peak_mb = (
                        torch.cuda.max_memory_allocated(gpu_device) / (1024.0 * 1024.0)
                        if gpu_device.type == "cuda"
                        else 0.0
                    )
                    step_tag = (
                        f"Step {global_step:4d}/{end_step} (+{local_step}/{steps})"
                        if start_step > 0
                        else f"Step {global_step:4d}/{end_step}"
                    )
                    _log(
                        f"{step_tag} | loss={step_loss_val:.4f} (s={last_sigma_val:.2f}) | "
                        f"ema={ema_loss:.4f} | lr={used_lr:.2e} | {sec_per_step:.2f}s/it | peakVRAM={vram_peak_mb:.0f}MB"
                    )

            # -----------------------------------------------------------------
            # Export Clean LORA_MODEL Dictionary on CPU + LoRA Health Report
            # -----------------------------------------------------------------
            _log(_compute_lora_health_stats(lora_wrappers))

            out_dtype_map = {
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
                "fp32": torch.float32,
            }
            export_dtype = out_dtype_map.get(save_dtype, torch.bfloat16)

            lora_state_dict: Dict[str, torch.Tensor] = {}
            for w in lora_wrappers:
                lora_state_dict[f"{w.full_key}.lora_down.weight"] = (
                    w.lora_down.detach().to(device=cpu_device, dtype=export_dtype).contiguous()
                )
                lora_state_dict[f"{w.full_key}.lora_up.weight"] = (
                    w.lora_up.detach().to(device=cpu_device, dtype=export_dtype).contiguous()
                )
                lora_state_dict[f"{w.full_key}.alpha"] = torch.tensor(float(w.alpha), dtype=torch.float32)

            total_time = time.time() - t_start
            peak_mb = (
                torch.cuda.max_memory_allocated(gpu_device) / (1024.0 * 1024.0)
                if gpu_device.type == "cuda"
                else 0.0
            )
            _log(
                f"Training complete in {total_time:.1f}s | End step: {end_step} | "
                f"Exported {len(lora_wrappers)} LoRA layers ({len(lora_state_dict)} tensors, {save_dtype}) | "
                f"Peak VRAM: {peak_mb:.0f} MB"
            )

            return (lora_state_dict, "\n".join(log_lines), int(end_step))

        finally:
            # Always clear runtime caches/profiler/checks and restore model cleanly
            _ACTIVE_DEQUANT_CACHE = None
            _ACTIVE_PROFILER = None
            _ACTIVE_INTEGRITY_CHECK = None
            _FORCE_DEQUANT_FORWARD = False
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