import functools
import math
import re
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.lora
import comfy.model_management as mm
import comfy.ops


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
STANDARD_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_REGISTERED_CK_AUTOGRAD: Set[str] = set()


# =============================================================================
# Shared Runtime State & Step Micro-Profiler
# =============================================================================

class TrainerRuntimeState:
    """Shared mutable runtime hooks cleanly accessible across trainer modules."""

    def __init__(self):
        self.dequant_cache: Optional[Dict[int, Tuple[torch.Tensor, Optional[torch.Tensor]]]] = None
        self.profiler: Optional["StepProfiler"] = None
        self.integrity_check: Optional[Dict[str, Any]] = None
        self.force_dequant_forward: bool = False

    def reset(self) -> None:
        if self.dequant_cache is not None:
            self.dequant_cache.clear()
        self.dequant_cache = None
        self.profiler = None
        self.integrity_check = None
        self.force_dequant_forward = False


RUNTIME = TrainerRuntimeState()


class StepProfiler:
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

    def sync(self) -> None:
        if self.gpu_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.gpu_device)

    def start(self) -> float:
        if not self.enabled:
            return 0.0
        self.sync()
        return time.perf_counter()

    def stop(self, name: str, t0: float, count: int = 1) -> None:
        if not self.enabled:
            return
        self.sync()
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


def prof_start() -> float:
    prof = RUNTIME.profiler
    return prof.start() if (prof is not None and prof.enabled) else 0.0


def prof_stop(name: str, t0: float, count: int = 1) -> None:
    prof = RUNTIME.profiler
    if prof is not None and prof.enabled:
        prof.stop(name, t0, count=count)


def prof_inc(name: str, delta: int = 1) -> None:
    prof = RUNTIME.profiler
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
    t0 = prof_start()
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
        prof_stop("rope_torch", t0, count=1)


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


def ensure_comfy_kitchen_rope_autograd() -> int:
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


def patch_comfy_kitchen_rope() -> List[Tuple[Any, str, Any]]:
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

def disable_inference_mode(fn):
    """Exits ComfyUI's outer torch.inference_mode() wrapper so autograd is active during training."""
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        with torch.inference_mode(False):
            return fn(*args, **kwargs)
    return _wrapped


def clone_if_inference(val: Any) -> Any:
    """Converts inference-mode tensors into regular autograd-compatible tensors."""
    if isinstance(val, torch.Tensor):
        return val.detach().clone() if val.is_inference() else val
    if isinstance(val, list):
        return [clone_if_inference(x) for x in val]
    if isinstance(val, tuple):
        return tuple(clone_if_inference(x) for x in val)
    if isinstance(val, dict):
        return {k: clone_if_inference(v) for k, v in val.items()}
    return val


def de_inference_standard_tensors(module: nn.Module) -> int:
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
# Block Parsing, Architecture Discovery & Universal LoRA Key Indexing
# =============================================================================

def parse_block_spec(spec: str, total_blocks: int) -> Set[int]:
    """Parses strings like '10-16', '8..13', '0, 10-15', or 'all' into block indices."""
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


def is_linear_like(mod: nn.Module) -> bool:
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


def is_quantized_linear(mod: nn.Module) -> bool:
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


def collect_linear_targets(root_mod: nn.Module) -> List[Tuple[nn.Module, str, str, nn.Module]]:
    """Recursively collects linear-like modules without descending into already matched leaves."""
    results: List[Tuple[nn.Module, str, str, nn.Module]] = []

    def _walk(parent: nn.Module, prefix: str):
        for child_name, child_mod in parent.named_children():
            rel_path = f"{prefix}.{child_name}" if prefix else child_name
            if is_linear_like(child_mod):
                results.append((parent, child_name, rel_path, child_mod))
            else:
                _walk(child_mod, rel_path)

    _walk(root_mod, "")
    return results


def format_module_dump(mod: nn.Module, limit: int = 40) -> str:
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


def _strip_lora_model_prefix(key: str) -> str:
    """Normalizes LoRA base key by stripping framework-specific model prefixes."""
    k = key
    for prefix in (
        "base_model.model.diffusion_model.",
        "base_model.model.",
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
        "unet.",
        "lora_unet_",
        "lora_transformer_",
        "lora_dit_",
    ):
        if k.startswith(prefix):
            k = k[len(prefix):]
            break
    return k


def index_lora_state_dict(
    lora_sd: Optional[Dict[str, torch.Tensor]],
) -> Dict[str, Any]:
    """
    Indexes a LoRA / training-adapter state_dict across ComfyUI, Ostris AI-Toolkit, PEFT, and Kohya formats.
    Returns {'by_dot': ..., 'by_us': ..., 'total_pairs': int, 'sample_keys': list[str]}.
    """
    raw_pairs: Dict[str, Dict[str, Any]] = {}
    if not lora_sd:
        return {"by_dot": {}, "by_us": {}, "total_pairs": 0, "sample_keys": []}

    suffix_map = [
        (".lora_down.weight", "down"),
        (".lora_up.weight", "up"),
        (".lora_A.weight", "down"),
        (".lora_B.weight", "up"),
        (".lora_A.default.weight", "down"),
        (".lora_B.default.weight", "up"),
        (".lora.down.weight", "down"),
        (".lora.up.weight", "up"),
        (".alpha", "alpha"),
        (".lora_alpha", "alpha"),
    ]

    for rk, rv in lora_sd.items():
        if not isinstance(rv, torch.Tensor):
            continue
        for suf, role in suffix_map:
            if rk.endswith(suf):
                base_k = rk[: -len(suf)]
                entry = raw_pairs.setdefault(base_k, {})
                if role == "alpha":
                    entry["alpha"] = float(rv.item())
                else:
                    entry[role] = rv
                break

    by_dot: Dict[str, Dict[str, Any]] = {}
    by_us: Dict[str, Dict[str, Any]] = {}
    sample_keys: List[str] = []
    valid_count = 0

    for raw_k, entry in raw_pairs.items():
        if "down" not in entry or "up" not in entry:
            continue
        valid_count += 1
        canon = _strip_lora_model_prefix(raw_k)
        if len(sample_keys) < 5:
            sample_keys.append(canon)
        by_dot[raw_k] = entry
        by_dot[canon] = entry
        by_us[canon.replace(".", "_")] = entry

    return {
        "by_dot": by_dot,
        "by_us": by_us,
        "total_pairs": valid_count,
        "sample_keys": sample_keys,
    }


def lookup_lora_entry(indexed: Dict[str, Any], full_key: str) -> Optional[Dict[str, Any]]:
    """Looks up a model linear key (e.g. 'diffusion_model.blocks.10.attn.wq') in an indexed LoRA dict."""
    if not indexed or indexed.get("total_pairs", 0) == 0:
        return None
    by_dot = indexed["by_dot"]
    if full_key in by_dot:
        return by_dot[full_key]
    canon = _strip_lora_model_prefix(full_key)
    if canon in by_dot:
        return by_dot[canon]
    by_us = indexed["by_us"]
    us_key = canon.replace(".", "_")
    if us_key in by_us:
        return by_us[us_key]
    return None


# =============================================================================
# Quantization-Safe Linear Autograd, Frozen Training Adapter & LoRA Wrapper
# =============================================================================

def dequantize_linear_weight(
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
        w_probe, _ = dequantize_linear_weight(base_module, probe_device, torch.float16)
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
        cache = RUNTIME.dequant_cache
        mod_id = id(base_module)

        if cache is not None and mod_id in cache:
            w, b = cache[mod_id]
            prof_inc("dequant_hit", 1)
        else:
            t0 = prof_start()
            w, b = dequantize_linear_weight(base_module, x.device, compute_dtype, sample_x=x_c)
            prof_stop("dequant", t0, count=1)
            prof_inc("dequant_miss", 1)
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
        cache = RUNTIME.dequant_cache
        mod_id = id(base_module)

        if cache is not None and mod_id in cache:
            w, _ = cache[mod_id]
            prof_inc("dequant_hit", 1)
        else:
            t0 = prof_start()
            w, _ = dequantize_linear_weight(base_module, grad_output.device, compute_dtype, sample_x=go_c)
            prof_stop("dequant", t0, count=1)
            prof_inc("dequant_miss", 1)

        # y = x @ W^T + b  =>  dL/dx = dL/dy @ W
        grad_x = torch.matmul(go_c, w)
        if cache is None:
            del w
        return grad_x.to(dtype=ctx.x_dtype), None, None


class QuantSafeLoRALinear(nn.Module):
    """
    Wraps a frozen (possibly 4-bit/8-bit quantized) linear module:
      - Under no_grad: executes fast native base_module(x) kernel directly.
      - Under grad: runs QuantSafeFrozenLinearFn for quant-safe gradients.
      - Optional frozen training_adapter buffers (adapter_down / adapter_up) for de-distillation
        (e.g. krea2_turbo_training_adapter_v1) — moves with the block and never leaks into exported LoRA.
      - Optional trainable fp32 LoRA parameters (lora_down / lora_up) resident on GPU.
    """

    def __init__(
        self,
        base_module: nn.Module,
        full_key: str,
        compute_dtype: torch.dtype,
        trainable: bool = False,
        rank: int = 32,
        alpha: float = 16.0,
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

        # Frozen training-adapter buffers (swapped automatically along with parent block)
        self.register_buffer("adapter_down", None, persistent=False)
        self.register_buffer("adapter_up", None, persistent=False)
        self.adapter_scale: float = 1.0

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

    def attach_frozen_adapter(
        self,
        w_down: torch.Tensor,
        w_up: torch.Tensor,
        src_alpha: Optional[float] = None,
        strength: float = 1.0,
    ) -> bool:
        """Attaches a frozen low-rank de-distillation training adapter to this linear layer."""
        if not isinstance(w_down, torch.Tensor) or not isinstance(w_up, torch.Tensor):
            return False
        if w_down.ndim != 2 or w_up.ndim != 2 or w_down.shape[0] != w_up.shape[1]:
            return False

        a_rank = int(w_down.shape[0])
        a_in = int(w_down.shape[1])
        a_out = int(w_up.shape[0])

        if isinstance(self.in_features, int) and self.in_features != a_in:
            return False
        if isinstance(self.out_features, int) and self.out_features != a_out:
            return False

        # Place on the same device as base_module so subsequent block placement moves them together
        base_w = getattr(self.base_module, "weight", None)
        dev = base_w.device if isinstance(base_w, torch.Tensor) else torch.device("cpu")

        eff_alpha = float(src_alpha) if src_alpha is not None else float(a_rank)
        self.adapter_scale = float(strength) * (eff_alpha / float(max(1, a_rank)))
        self.adapter_down = w_down.detach().to(device=dev, dtype=self.compute_dtype).contiguous()
        self.adapter_up = w_up.detach().to(device=dev, dtype=self.compute_dtype).contiguous()
        return True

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
        if not torch.is_grad_enabled():
            base_out = None
            if self._native_no_grad_ok and not RUNTIME.force_dequant_forward:
                try:
                    base_out = self.base_module(x)
                except Exception:
                    self._native_no_grad_ok = False
                    base_out = None

                # Step-1 integrity probe: verify native quantized forward matches dequantized linear math
                ic = RUNTIME.integrity_check
                if base_out is not None and ic is not None and len(ic["dequant_errs"]) < 6:
                    x_c = x.to(dtype=self.compute_dtype)
                    w_chk, b_chk = dequantize_linear_weight(self.base_module, x.device, self.compute_dtype, sample_x=x_c)
                    dq_out = F.linear(x_c, w_chk, b_chk)
                    diff_norm = float(torch.linalg.vector_norm((base_out.float() - dq_out.float())).item())
                    ref_norm = float(torch.linalg.vector_norm(base_out.float()).item()) + 1e-8
                    rel_err = diff_norm / ref_norm
                    w_raw = getattr(self.base_module, "weight", None)
                    layout = getattr(w_raw, "_layout_cls", getattr(w_raw, "layout_type", type(w_raw).__name__))
                    ic["dequant_errs"].append((self.full_key, rel_err, str(layout)))
                    if rel_err > 0.03:
                        RUNTIME.force_dequant_forward = True
                        base_out = dq_out.to(dtype=x.dtype)
                    del w_chk, b_chk, dq_out

            if base_out is None:
                x_c = x.to(dtype=self.compute_dtype)
                t0 = prof_start()
                w, b = dequantize_linear_weight(self.base_module, x.device, self.compute_dtype, sample_x=x_c)
                prof_stop("dequant", t0, count=1)
                prof_inc("dequant_miss", 1)
                base_out = F.linear(x_c, w, b).to(dtype=x.dtype)
                del w, b
        else:
            base_out = QuantSafeFrozenLinearFn.apply(x, self.base_module, self.compute_dtype)

        # Frozen de-distillation training adapter (participates in dx autograd when grad is enabled)
        if self.adapter_down is not None and self.adapter_up is not None:
            ax = x.to(dtype=self.adapter_down.dtype)
            ad_out = F.linear(F.linear(ax, self.adapter_down), self.adapter_up) * self.adapter_scale
            base_out = base_out + ad_out.to(dtype=base_out.dtype)

        if not self.trainable or self.lora_down is None or self.lora_up is None:
            return base_out

        lx = x.to(dtype=torch.float32)
        if self.dropout is not None and self.training:
            lx = self.dropout(lx)
        lora_out = F.linear(F.linear(lx, self.lora_down), self.lora_up) * self.scale
        return base_out + lora_out.to(dtype=base_out.dtype)


# =============================================================================
# LoRA Health Metrics & ComfyUI Key Binding Verification
# =============================================================================

@torch.no_grad()
def compute_lora_spectral_metrics(
    lora_wrappers: List[QuantSafeLoRALinear],
) -> Tuple[float, float, float, str]:
    """
    Computes exact Spectral (max singular value) and RMS norms across trained LoRA layers on CPU
    using compact (r x r) QR factorization (zero VRAM overhead, ~5-15ms on CPU).
    Returns (max_spec, mean_spec, mean_rms, peak_layer_short_key).
    """
    specs: List[float] = []
    rmss: List[float] = []
    max_spec = -1.0
    peak_key = ""

    for w in lora_wrappers:
        if w.lora_down is None or w.lora_up is None:
            continue
        A = w.lora_down.detach().float().cpu()  # [r, in]
        B = w.lora_up.detach().float().cpu()    # [out, r]
        s = abs(float(w.scale))
        if s == 0.0:
            s1 = 0.0
            rms = 0.0
        else:
            gb = B.T @ B
            ga = A @ A.T
            frob_sq = float(torch.sum(gb * ga).clamp_min(0.0).item())
            frob = s * math.sqrt(frob_sq)
            rms = frob / math.sqrt(float(B.shape[0] * A.shape[1]))
            try:
                _, rb = torch.linalg.qr(B, mode="r")
                _, ra = torch.linalg.qr(A.T, mode="r")
                s1 = s * float(torch.linalg.svdvals(rb @ ra.T)[0].item())
            except Exception:
                s1 = 0.0
        specs.append(s1)
        rmss.append(rms)
        if s1 > max_spec:
            max_spec = s1
            peak_key = w.full_key.replace("diffusion_model.", "")

    if not specs:
        return 0.0, 0.0, 0.0, ""
    return max_spec, sum(specs) / len(specs), sum(rmss) / len(rmss), peak_key


def format_lora_health_report(
    max_spec: float,
    mean_spec: float,
    mean_rms: float,
    peak_key: str,
) -> str:
    """Formats a human-readable LoRA health verdict from exact Spectral and RMS metrics."""
    if max_spec < 0.25:
        verdict = "UNDER-TRAINED (weights barely moved)"
    elif max_spec <= 2.2:
        verdict = "HEALTHY range"
    elif max_spec <= 3.5:
        verdict = "STRONG (check optimal strength around 0.6-0.9)"
    else:
        verdict = "OVER-COOKED (may burn at strength 1.0)"
    peak_info = f" [{peak_key}]" if peak_key else ""
    return (
        f"LoRA Health: Spectral max={max_spec:.3f}{peak_info}, mean={mean_spec:.3f} | "
        f"RMS mean={mean_rms:.5f} | Status: {verdict}"
    )


def verify_comfy_lora_binding(
    base_model: Any,
    lora_state_dict: Dict[str, torch.Tensor],
    expected_layers: int,
) -> str:
    """Verifies that ComfyUI's native LoRA loader accepts all exported LoRA keys for base_model."""
    try:
        key_map = comfy.lora.model_lora_keys_unet(base_model, {})
        loaded = comfy.lora.load_lora(lora_state_dict, key_map)
        accepted = len(loaded)
        status = "OK" if accepted == expected_layers else "MISMATCH"
        return f"ComfyUI LoRA key binding check: accepted={accepted}/{expected_layers} ({status})"
    except Exception as e:
        return f"ComfyUI LoRA key binding check skipped ({type(e).__name__}: {e})"


# =============================================================================
# Zero-Copy CPU Offload, VRAM Residency & Deterministic Gradient Checkpointing
# =============================================================================

def _has_trainable_lora(module: nn.Module) -> bool:
    return any(isinstance(m, QuantSafeLoRALinear) and m.trainable for m in module.modules())


def move_module_base_only(module: nn.Module, device: torch.device, non_blocking: bool = False) -> None:
    """
    Moves frozen base weights/buffers (including frozen training-adapter buffers) to target device
    using native module.to() while leaving trainable lora_down / lora_up resident on GPU.
    """
    if not _has_trainable_lora(module):
        module.to(device=device, non_blocking=non_blocking)
        return

    for child in module.children():
        if isinstance(child, QuantSafeLoRALinear):
            child.base_module.to(device=device, non_blocking=non_blocking)
            for buf_name in ("adapter_down", "adapter_up"):
                b = child._buffers.get(buf_name, None)
                if b is not None and b.device != device:
                    child._buffers[buf_name] = b.to(device=device, non_blocking=non_blocking)
        else:
            move_module_base_only(child, device, non_blocking=non_blocking)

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
            for buf_name in ("adapter_down", "adapter_up"):
                b = mod._buffers.get(buf_name, None)
                if b is not None and id(b) not in seen:
                    seen.add(id(b))
                    total += b.numel() * b.element_size()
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


def estimate_block_dequant_cache_mb(block: nn.Module, compute_dtype: torch.dtype) -> float:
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


def probe_block_vram_mb(block: nn.Module, gpu_device: torch.device, cpu_device: torch.device) -> float:
    """Measures the real GPU VRAM footprint of a single transformer block in MB."""
    if gpu_device.type != "cuda":
        return _estimate_module_bytes(block) / (1024.0 * 1024.0)

    move_module_base_only(block, cpu_device)
    torch.cuda.synchronize(gpu_device)
    mem_before = torch.cuda.memory_allocated(gpu_device)
    move_module_base_only(block, gpu_device)
    torch.cuda.synchronize(gpu_device)
    mem_after = torch.cuda.memory_allocated(gpu_device)
    move_module_base_only(block, cpu_device)
    delta_mb = (mem_after - mem_before) / (1024.0 * 1024.0)
    if delta_mb > 1.0:
        return float(delta_mb)
    return max(1.0, _estimate_module_bytes(block) / (1024.0 * 1024.0))


class ZeroCopyBlockOffloader:
    """
    Keeps frozen master weights (including frozen training-adapter buffers) on CPU RAM and eliminates GPU->CPU copy:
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
            for buf_name in ("adapter_down", "adapter_up"):
                b = mod._buffers.get(buf_name, None)
                if b is not None:
                    self.buf_entries.append((mod, buf_name, b))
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
        t0 = prof_start()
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
        prof_stop("swap_gpu", t0, count=1)

    def offload_to_cpu(self) -> None:
        if not self._on_gpu:
            return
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
      - Step-1 recompute integrity verification.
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

        safe_flat_args = tuple(
            val.detach().clone() if (isinstance(val, torch.Tensor) and val.is_floating_point()) else val
            for val in flat_args
        )
        args, kwargs = _unflatten_call_args(safe_flat_args, kw_keys, num_pos)

        t_fwd = prof_start()
        wrapper._to_gpu()
        try:
            with torch.no_grad():
                out = wrapper.block(*args, **kwargs)
        finally:
            wrapper._to_cpu()
            prof_stop("grad_fwd", t_fwd, count=1)

        ic = RUNTIME.integrity_check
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

        prev_cache = RUNTIME.dequant_cache
        block_cache: Optional[Dict[int, Tuple[torch.Tensor, Optional[torch.Tensor]]]] = (
            {} if wrapper.enable_dequant_cache else None
        )
        RUNTIME.dequant_cache = block_cache

        wrapper._to_gpu()
        try:
            with torch.inference_mode(False), torch.enable_grad():
                t_rec = prof_start()
                out = wrapper.block(*args, **kwargs)
                prof_stop("bwd_recompute", t_rec, count=1)

                ic = RUNTIME.integrity_check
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
                    t_bg = prof_start()
                    torch.autograd.backward(valid_outs, valid_grads)
                    prof_stop("bwd_grad", t_bg, count=1)
        finally:
            if block_cache is not None:
                block_cache.clear()
            RUNTIME.dequant_cache = prev_cache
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
      - 'train':  Trainable block -> SwappedCheckpointFn, optionally swapped (base + frozen adapter weights).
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
            t_pf = prof_start()
            try:
                with torch.no_grad():
                    self._to_gpu()
                    try:
                        return self.block(*args, **kwargs)
                    finally:
                        self._to_cpu()
            finally:
                prof_stop("prefix_fwd", t_pf, count=1)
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