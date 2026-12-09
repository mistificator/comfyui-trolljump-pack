import collections
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import comfy.lora

try:
    from comfy.patcher_extension import WrappersMP
    _HAS_OUTER_SAMPLE_WRAPPER = True
except ImportError:
    WrappersMP = None
    _HAS_OUTER_SAMPLE_WRAPPER = False

from .lora_static_scanner import (
    _clean_base_key,
    _extract_model_skeleton,
    _flatten_lora_pair,
    _normalize_values,
    _parse_arch_coords,
    _render_heatmap_image,
    _safe_console_print,
    _unpack_model_patch_item,
)


# ---------------------------------------------------------------------------
# Tensor & Hook Compilation Helpers
# ---------------------------------------------------------------------------

def _extract_first_tensor(obj) -> torch.Tensor | None:
    """Safely extracts the first torch.Tensor from module forward inputs/outputs."""
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if isinstance(item, torch.Tensor):
                return item
    return None


def _safe_compute_dtype(dtype: torch.dtype) -> torch.dtype:
    """Returns a standard floating dtype safe for matmul/conv (guards against FP8 activations)."""
    if dtype in (torch.float16, torch.bfloat16, torch.float32):
        return dtype
    return torch.float32


def _detach_usable_tensor(t: torch.Tensor) -> torch.Tensor:
    """Detaches a tensor and dequantizes quantized tensor subclasses if needed."""
    out = t.detach()
    if hasattr(out, "dequantize"):
        try:
            out = out.dequantize()
        except Exception:
            pass
    return out


def _apply_conv(
    module: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    use_module_params: bool = True,
) -> torch.Tensor:
    """Dispatches 1D/2D/3D convolution matching the hooked nn.Conv module."""
    if isinstance(module, torch.nn.Conv1d):
        conv_fn = F.conv1d
    elif isinstance(module, torch.nn.Conv2d):
        conv_fn = F.conv2d
    elif isinstance(module, torch.nn.Conv3d):
        conv_fn = F.conv3d
    else:
        raise TypeError(f"Unsupported conv module: {type(module).__name__}")

    if use_module_params:
        return conv_fn(
            x,
            weight,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
        )
    return conv_fn(x, weight)


def _extract_timestep_scalar(timestep) -> float:
    """Extracts a representative float timestep/sigma from apply_model params."""
    if isinstance(timestep, torch.Tensor):
        try:
            return float(timestep.detach().float().mean().item())
        except Exception:
            return 0.0
    try:
        return float(timestep)
    except Exception:
        return 0.0


def _compile_layer_probe(module: torch.nn.Module, patch_list: list) -> dict | None:
    """
    Precompiles low-overhead probe operators for a single patched nn.Module.
    For Linear low-rank LoRAs, precomputes the small (r x r) Gram matrix G_B = B^T B
    on CPU so forward hooks never need to materialize full output perturbation tensors.
    """
    is_linear = isinstance(module, torch.nn.Linear)
    is_conv = isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d))

    # Group linear low-rank patches by offset so overlapping patches sum exactly
    # and disjoint output slices sum orthogonally in squared norm.
    linear_groups = collections.defaultdict(list)  # offset_key -> list[(B_scaled, A, rank)]
    fallback_ops = []

    total_rank = 0
    patch_types = set()
    patch_count = 0
    last_alpha = None
    last_scale = None
    inferred_shape = None

    for item in patch_list:
        if not isinstance(item, tuple) or len(item) < 2:
            continue

        strength_patch = float(item[0])
        patch_obj = item[1]
        strength_model = float(item[2]) if len(item) >= 3 and item[2] is not None else 1.0
        offset = item[3] if len(item) >= 4 else None
        eff_strength = strength_patch * strength_model

        if abs(eff_strength) < 1e-12:
            continue

        ptype, pdata = _unpack_model_patch_item(patch_obj)
        patch_types.add(ptype)

        if ptype == "lora" and isinstance(pdata, tuple) and len(pdata) >= 2:
            up = pdata[0]
            down = pdata[1]
            alpha = pdata[2] if len(pdata) > 2 else None
            mid = pdata[3] if len(pdata) > 3 else None

            if not (isinstance(up, torch.Tensor) and isinstance(down, torch.Tensor)):
                continue

            rank = int(down.shape[0])
            total_rank += rank
            patch_count += 1

            if alpha is not None:
                alpha_val = (
                    float(alpha.detach().cpu().float().mean().item())
                    if isinstance(alpha, torch.Tensor)
                    else float(alpha)
                )
                scale = eff_strength * (alpha_val / float(max(1, rank)))
            else:
                alpha_val = float(rank)
                scale = eff_strength

            last_alpha = alpha_val
            last_scale = scale

            # Fast path: standard 2D Linear LoRA (including sliced QKV offsets)
            if is_linear and mid is None and up.ndim == 2 and down.ndim == 2:
                b_mat, a_mat = _flatten_lora_pair(up, down, None)
                inferred_shape = [int(b_mat.shape[0]), int(a_mat.shape[1])]

                off_key = None
                if isinstance(offset, tuple) and len(offset) == 3:
                    off_key = (int(offset[0]), int(offset[1]), int(offset[2]))

                linear_groups[off_key].append((b_mat.float() * scale, a_mat.float(), rank))
            else:
                # Fallback path for Conv1d/2d/3d / LoCon layers
                fallback_ops.append({
                    "kind": "conv_lora" if is_conv else "generic_lora",
                    "up": up.detach().to(device="cpu"),
                    "down": down.detach().to(device="cpu"),
                    "mid": mid.detach().to(device="cpu") if isinstance(mid, torch.Tensor) else None,
                    "scale": scale,
                    "offset": offset,
                })
                inferred_shape = [int(up.shape[0]), int(down.shape[1])]

        elif ptype == "diff" and pdata is not None:
            diff_t = pdata[0] if isinstance(pdata, (tuple, list)) else pdata
            if isinstance(diff_t, torch.Tensor):
                patch_count += 1
                # Avoid overwriting a 2D/4D weight shape with a 1D bias shape
                if inferred_shape is None or diff_t.ndim >= 2:
                    inferred_shape = [int(d) for d in diff_t.shape]
                fallback_ops.append({
                    "kind": "dense_diff",
                    "diff": diff_t.detach().to(device="cpu"),
                    "scale": eff_strength,
                    "offset": offset,
                })

    # Compile grouped linear low-rank ops into compact (A_cpu, G_B_cpu, in_slice) tuples
    fast_linear_ops = []
    for off_key, factors in linear_groups.items():
        in_slice = None
        if off_key is not None and off_key[0] == 1:
            in_slice = (off_key[1], off_key[1] + off_key[2])

        # Group by matching (m, n) inside the same offset bucket
        by_shape = collections.defaultdict(list)
        for b_s, a_m, _r in factors:
            by_shape[(b_s.shape[0], a_m.shape[1])].append((b_s, a_m))

        for _, pair_list in by_shape.items():
            if len(pair_list) == 1:
                b_cat, a_cat = pair_list[0]
            else:
                b_cat = torch.cat([p[0] for p in pair_list], dim=1)
                a_cat = torch.cat([p[1] for p in pair_list], dim=0)

            # Precompute exact (r_tot x r_tot) Gram matrix of B_scaled in float32
            b_f32 = b_cat.float()
            gram_b = torch.matmul(b_f32.T, b_f32).contiguous()
            # Keep A in fp16 on CPU to minimize PCIe bandwidth during hooks
            a_store = a_cat.to(dtype=torch.float16).contiguous()
            fast_linear_ops.append((a_store, gram_b, in_slice))

    if not fast_linear_ops and not fallback_ops:
        return None

    return {
        "fast_linear_ops": fast_linear_ops,
        "fallback_ops": fallback_ops,
        "rank": total_rank if total_rank > 0 else None,
        "alpha": last_alpha,
        "scale": last_scale,
        "shape": inferred_shape,
        "patch_type": "multi" if patch_count > 1 else (next(iter(patch_types)) if patch_types else "lora"),
        "patch_count": patch_count,
    }


def _eval_probe_delta_sq(
    module: torch.nn.Module,
    x: torch.Tensor,
    y_shape: tuple[int, ...],
    probe: dict,
) -> float:
    """
    Evaluates ||delta_y||_2^2 for a hooked module under torch.no_grad().
    Uses the O(r^2) Gram trick for standard linear LoRA projections and guards
    against FP8 / quantized activation dtypes.
    """
    delta_sq = 0.0
    x_clean = _detach_usable_tensor(x)
    device = x_clean.device
    work_dtype = _safe_compute_dtype(x_clean.dtype)
    x_work = x_clean if x_clean.dtype == work_dtype else x_clean.to(dtype=work_dtype)

    is_conv = isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d))

    # 1. Ultra-fast Gram path for Linear low-rank LoRAs
    if probe["fast_linear_ops"]:
        x_2d = x_work.reshape(-1, x_work.shape[-1])
        for a_cpu, gram_b_cpu, in_slice in probe["fast_linear_ops"]:
            x_cur = x_2d[:, in_slice[0] : in_slice[1]] if in_slice is not None else x_2d
            if x_cur.shape[-1] != a_cpu.shape[1]:
                continue

            a_dev = a_cpu.to(device=device, dtype=work_dtype)
            h = torch.matmul(x_cur, a_dev.T).float()
            if not torch.isfinite(h).all():
                a_dev_f = a_cpu.to(device=device, dtype=torch.float32)
                h = torch.matmul(x_cur.float(), a_dev_f.T)

            gram_h = torch.matmul(h.T, h)
            gram_b = gram_b_cpu.to(device=device)
            val = float(torch.sum(gram_b * gram_h).item())
            if val > 0.0 and math.isfinite(val):
                delta_sq += val

    # 2. Fallback path for Conv1d/2d/3d / LoCon / Dense Diff / Bias Diff
    if probe["fallback_ops"]:
        y_numel = 1
        for d in y_shape:
            y_numel *= int(d)

        for op in probe["fallback_ops"]:
            kind = op["kind"]
            scale = float(op["scale"])
            offset = op["offset"]

            if kind == "dense_diff":
                diff_dev = op["diff"].to(device=device, dtype=work_dtype)

                if diff_dev.ndim == 1:
                    # 1D bias perturbation broadcast across batch/tokens/spatial dims
                    if y_numel > 0 and len(y_shape) >= 1:
                        ch_dim = int(y_shape[1]) if (is_conv and len(y_shape) >= 2) else int(y_shape[-1])
                        positions = y_numel // max(1, ch_dim)
                        b_sq = float(torch.sum((diff_dev.float() * scale) ** 2).item())
                        val = float(positions) * b_sq
                        if val > 0.0 and math.isfinite(val):
                            delta_sq += val

                elif isinstance(module, torch.nn.Linear) and diff_dev.ndim == 2:
                    x_in = x_work
                    if isinstance(offset, tuple) and len(offset) == 3 and offset[0] == 1:
                        x_in = x_work[..., offset[1] : offset[1] + offset[2]]
                    if x_in.shape[-1] == diff_dev.shape[1]:
                        dy = F.linear(x_in, diff_dev) * scale
                        val = float(torch.sum(dy.float() ** 2).item())
                        if val > 0.0 and math.isfinite(val):
                            delta_sq += val

                elif is_conv and diff_dev.ndim == x_work.ndim:
                    x_in = x_work
                    if isinstance(offset, tuple) and len(offset) == 3 and offset[0] == 1:
                        x_in = x_work[:, offset[1] : offset[1] + offset[2]]
                    if x_in.shape[1] == diff_dev.shape[1] * module.groups:
                        dy = _apply_conv(module, x_in, diff_dev, use_module_params=True) * scale
                        val = float(torch.sum(dy.float() ** 2).item())
                        if val > 0.0 and math.isfinite(val):
                            delta_sq += val

            elif kind == "conv_lora" and is_conv:
                x_in = x_work
                if isinstance(offset, tuple) and len(offset) == 3 and offset[0] == 1:
                    x_in = x_work[:, offset[1] : offset[1] + offset[2]]

                up_d = op["up"].to(device=device, dtype=work_dtype)
                down_d = op["down"].to(device=device, dtype=work_dtype)
                mid_d = op["mid"].to(device=device, dtype=work_dtype) if op["mid"] is not None else None

                if down_d.ndim == x_in.ndim and up_d.ndim == x_in.ndim:
                    if mid_d is not None:
                        h = _apply_conv(module, x_in, down_d, use_module_params=False)
                        h = _apply_conv(module, h, mid_d, use_module_params=True)
                        dy = _apply_conv(module, h, up_d, use_module_params=False) * scale
                    else:
                        h = _apply_conv(module, x_in, down_d, use_module_params=True)
                        dy = _apply_conv(module, h, up_d, use_module_params=False) * scale
                    val = float(torch.sum(dy.float() ** 2).item())
                    if val > 0.0 and math.isfinite(val):
                        delta_sq += val

            elif kind == "generic_lora":
                b_mat, a_mat = _flatten_lora_pair(op["up"], op["down"], op["mid"])
                x_2d = x_work.reshape(-1, x_work.shape[-1])
                if isinstance(offset, tuple) and len(offset) == 3 and offset[0] == 1:
                    x_2d = x_2d[:, offset[1] : offset[1] + offset[2]]
                if x_2d.shape[-1] == a_mat.shape[1]:
                    a_dev = a_mat.to(device=device, dtype=torch.float32)
                    b_dev = b_mat.to(device=device, dtype=torch.float32)
                    h = torch.matmul(x_2d.float(), a_dev.T)
                    gram_h = torch.matmul(h.T, h)
                    gram_b = torch.matmul(b_dev.T, b_dev)
                    val = (scale * scale) * float(torch.sum(gram_b * gram_h).item())
                    if val > 0.0 and math.isfinite(val):
                        delta_sq += val

    return delta_sq


# ---------------------------------------------------------------------------
# Profiling Session State (Passed Between Probe and Scanner)
# ---------------------------------------------------------------------------

class LoRAProfileSession:
    """Stores compiled probes and accumulated per-step dynamic activation statistics."""

    def __init__(
        self,
        source_desc: str,
        probes: dict[str, dict],
        skeleton_keys: set[str],
        unmatched_keys: list[str],
        sample_every_n: int = 1,
    ):
        self.source_desc = source_desc
        self.probes = probes  # clean_key -> compiled probe metadata
        self.skeleton_keys = skeleton_keys
        self.unmatched_keys = unmatched_keys
        self.sample_every_n = max(1, int(sample_every_n))

        self.consumed = False
        self.raw_call_counter = 0
        self.step_timesteps: list[float] = []
        self.step_mean_rel: list[float] = []
        self.step_max_rel: list[float] = []
        # clean_key -> list of (step_idx, rel_pct, delta_rms, abs_norm)
        self.layer_history: dict[str, list[tuple[int, float, float, float]]] = collections.defaultdict(list)
        self.total_hook_time_sec = 0.0
        self.hook_errors = 0

    def reset(self) -> None:
        """Clears previous run measurements when a new sampling pass starts."""
        self.consumed = False
        self.raw_call_counter = 0
        self.step_timesteps.clear()
        self.step_mean_rel.clear()
        self.step_max_rel.clear()
        self.layer_history.clear()
        self.total_hook_time_sec = 0.0
        self.hook_errors = 0

    def commit_step(self, timestep_val: float, step_accum: dict, hook_elapsed: float) -> None:
        """Finalizes per-layer statistics for a single diffusion forward call."""
        step_idx = len(self.step_timesteps)
        self.step_timesteps.append(timestep_val)
        self.total_hook_time_sec += hook_elapsed

        step_rels = []
        for clean_k, rec in step_accum.items():
            delta_sq, out_sq, numel = rec
            delta_norm = math.sqrt(max(0.0, delta_sq))
            out_norm = math.sqrt(max(0.0, out_sq))
            rel_pct = 100.0 * delta_norm / (out_norm + 1e-12)
            delta_rms = delta_norm / math.sqrt(float(max(1, numel)))

            self.layer_history[clean_k].append((step_idx, rel_pct, delta_rms, delta_norm))
            step_rels.append(rel_pct)

        if step_rels:
            self.step_mean_rel.append(float(np.mean(step_rels)))
            self.step_max_rel.append(float(np.max(step_rels)))
        else:
            self.step_mean_rel.append(0.0)
            self.step_max_rel.append(0.0)


# ---------------------------------------------------------------------------
# Node 1: LoRA_Dynamic_Probe (Attaches Wrapper & Hooks Before KSampler)
# ---------------------------------------------------------------------------

class LoRA_Dynamic_Probe:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "sample_every_n": (
                    "INT",
                    {"default": 1, "min": 1, "max": 20, "step": 1},
                ),
                "lora_strength": (
                    "FLOAT",
                    {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05},
                ),
            },
            "optional": {
                "lora": ("LORA_MODEL",),
            },
        }

    RETURN_TYPES = ("MODEL", "LORA_PROFILE_SESSION")
    RETURN_NAMES = ("model", "profile_session")
    FUNCTION = "attach_probe"
    CATEGORY = "advanced/loaders/Trolljump"

    def attach_probe(
        self,
        model,
        sample_every_n: int,
        lora_strength: float,
        lora=None,
    ):
        new_model = model.clone()

        # Determine which patches to profile
        target_patches = collections.defaultdict(list)
        if lora is not None and isinstance(lora, dict) and len(lora) > 0:
            source_desc = f"LORA_MODEL (dynamic probe, strength={lora_strength:.2f})"
            if abs(lora_strength) > 1e-9:
                key_map = comfy.lora.model_lora_keys_unet(new_model.model, {})
                loaded_patches = comfy.lora.load_lora(lora, key_map)
                new_model.add_patches(loaded_patches, strength_patch=lora_strength)
                for raw_k, patch_obj in loaded_patches.items():
                    # Preserve slice offsets from tuple keys like (weight_key, (dim, start, length))
                    offset = raw_k[1] if isinstance(raw_k, tuple) and len(raw_k) > 1 else None
                    target_patches[raw_k].append((lora_strength, patch_obj, 1.0, offset))
        else:
            source_desc = "MODEL.patches (dynamic runtime probe)"
            raw_patches = getattr(new_model, "patches", {}) or {}
            for raw_k, plist in raw_patches.items():
                if plist:
                    target_patches[raw_k].extend(plist)

        # Map diffusion_model submodules by canonical clean key
        inner = getattr(new_model, "model", None)
        diff_model = getattr(inner, "diffusion_model", None) if inner is not None else None
        module_map = {}
        if diff_model is not None:
            for mod_name, mod in diff_model.named_modules():
                if mod_name:
                    module_map[_clean_base_key(mod_name)] = mod

        skeleton_keys = _extract_model_skeleton(new_model)

        # Compile lightweight probes for every patched module
        compiled_probes = {}
        hook_targets = []  # list[(clean_key, nn.Module, probe_dict)]
        unmatched_keys = []

        # Aggregate raw keys that normalize to the same clean module key
        by_clean_key = collections.defaultdict(list)
        for raw_k, plist in target_patches.items():
            key_str = raw_k[0] if isinstance(raw_k, tuple) and len(raw_k) > 0 else str(raw_k)
            by_clean_key[_clean_base_key(key_str)].extend(plist)

        for clean_k, plist in by_clean_key.items():
            mod = module_map.get(clean_k)
            if mod is None:
                unmatched_keys.append(clean_k)
                continue
            probe = _compile_layer_probe(mod, plist)
            if probe is not None:
                compiled_probes[clean_k] = probe
                hook_targets.append((clean_k, mod, probe))

        session = LoRAProfileSession(
            source_desc=source_desc,
            probes=compiled_probes,
            skeleton_keys=skeleton_keys,
            unmatched_keys=unmatched_keys,
            sample_every_n=sample_every_n,
        )

        # Reset session at the start of every sampling pass so Cancel/OOM never leaks stale steps
        if _HAS_OUTER_SAMPLE_WRAPPER and hasattr(new_model, "add_wrapper"):
            def outer_sample_reset_wrapper(executor, *args, **kwargs):
                session.reset()
                return executor(*args, **kwargs)

            try:
                if hasattr(new_model, "add_wrapper_with_key"):
                    new_model.add_wrapper_with_key(
                        WrappersMP.OUTER_SAMPLE,
                        "trolljump_lora_dynamic_probe_reset",
                        outer_sample_reset_wrapper,
                    )
                else:
                    new_model.add_wrapper(WrappersMP.OUTER_SAMPLE, outer_sample_reset_wrapper)
            except Exception:
                pass

        # Chain any existing model_function_wrapper so other nodes keep working
        prev_wrapper = new_model.model_options.get("model_function_wrapper", None)

        def profiler_wrapper(apply_model_func, params):
            # Fallback auto-reset if sampler bypassed OUTER_SAMPLE
            if session.consumed:
                session.reset()

            call_num = session.raw_call_counter
            session.raw_call_counter += 1

            should_sample = (len(hook_targets) > 0) and (call_num % session.sample_every_n == 0)
            if not should_sample:
                if prev_wrapper is not None:
                    return prev_wrapper(apply_model_func, params)
                return apply_model_func(params["input"], params["timestep"], **params["c"])

            step_accum = {}
            hook_time = [0.0]
            handles = []

            def make_hook(c_key: str, probe_cfg: dict):
                def _hook(mod, inp, out):
                    t_h0 = time.perf_counter()
                    try:
                        with torch.no_grad():
                            x_t = _extract_first_tensor(inp)
                            y_t = _extract_first_tensor(out)
                            if x_t is None or y_t is None or y_t.numel() == 0:
                                return

                            y_clean = _detach_usable_tensor(y_t)
                            d_sq = _eval_probe_delta_sq(mod, x_t, tuple(y_clean.shape), probe_cfg)
                            y_norm = float(torch.linalg.vector_norm(y_clean.float()).item())
                            o_sq = y_norm * y_norm
                            n_el = int(y_clean.numel())

                            prev = step_accum.get(c_key)
                            if prev is None:
                                step_accum[c_key] = [d_sq, o_sq, n_el]
                            else:
                                prev[0] += d_sq
                                prev[1] += o_sq
                                prev[2] += n_el
                    except Exception:
                        session.hook_errors += 1
                    finally:
                        hook_time[0] += time.perf_counter() - t_h0
                return _hook

            try:
                for c_key, mod, probe_cfg in hook_targets:
                    handles.append(mod.register_forward_hook(make_hook(c_key, probe_cfg)))

                if prev_wrapper is not None:
                    result = prev_wrapper(apply_model_func, params)
                else:
                    result = apply_model_func(params["input"], params["timestep"], **params["c"])
            finally:
                # Guarantee zero hook leakage even on interrupt or OOM
                for h in handles:
                    try:
                        h.remove()
                    except Exception:
                        pass

            t_val = _extract_timestep_scalar(params.get("timestep", 0.0))
            session.commit_step(t_val, step_accum, hook_time[0])
            return result

        new_model.set_model_unet_function_wrapper(profiler_wrapper)
        return (new_model, session)


# ---------------------------------------------------------------------------
# Node 2: LoRA_Dynamic_Scanner (Builds Heatmap, Image & Report After Sampler)
# ---------------------------------------------------------------------------

_DYN_METRIC_MAP = {
    "Rel Impact Mean (%)": "rel_mean",
    "Rel Impact Peak (%)": "rel_max",
    "Delta RMS": "delta_rms",
    "Early Steps Rel (%)": "early_rel",
    "Mid Steps Rel (%)": "mid_rel",
    "Late Steps Rel (%)": "late_rel",
    "Delta L2 Norm": "abs_norm",
}

_DYN_METRIC_OPTIONS = [
    {"key": "rel_mean", "label": "Rel Mean (%)", "unit": "%"},
    {"key": "rel_max", "label": "Rel Peak (%)", "unit": "%"},
    {"key": "early_rel", "label": "Early Rel (%)", "unit": "%"},
    {"key": "mid_rel", "label": "Mid Rel (%)", "unit": "%"},
    {"key": "late_rel", "label": "Late Rel (%)", "unit": "%"},
    {"key": "delta_rms", "label": "Delta RMS", "unit": ""},
    {"key": "abs_norm", "label": "Delta L2", "unit": ""},
]


def _phase_ranges(num_steps: int) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Splits [0..num_steps) chronologically into Early, Mid, and Late slices."""
    if num_steps <= 0:
        return (0, 0), (0, 0), (0, 0)
    if num_steps == 1:
        return (0, 1), (0, 1), (0, 1)
    if num_steps == 2:
        return (0, 1), (0, 2), (1, 2)
    t1 = max(1, num_steps // 3)
    t2 = max(t1 + 1, (2 * num_steps) // 3)
    return (0, t1), (t1, t2), (t2, num_steps)


def _build_dynamic_report(
    session: LoRAProfileSession,
    metric_label: str,
    metric_key: str,
    scale_mode: str,
    heatmap_data: dict,
    all_entries: list[dict],
) -> str:
    rows = heatmap_data["rows"]
    stats = heatmap_data["stats"]
    num_steps = len(session.step_timesteps)
    is_pct = metric_key in ("rel_mean", "rel_max", "early_rel", "mid_rel", "late_rel")
    unit = "%" if is_pct else ""

    lines = []
    lines.append("=== Trolljump LoRA Dynamic Profiler ===")
    lines.append(f"Source:      {session.source_desc}")
    lines.append(f"Metric:      {metric_label} | Scale: {scale_mode}")
    if num_steps > 0:
        t_start = session.step_timesteps[0]
        t_end = session.step_timesteps[-1]
        lines.append(
            f"Sampling:    {num_steps} captured forward calls "
            f"(every {session.sample_every_n} call(s)) | "
            f"Timestep: {t_start:.4g} -> {t_end:.4g}"
        )
    elif len(session.probes) == 0:
        lines.append("Sampling:    0 hooked patches (lora_strength is 0.0 or no LoRA patches matched model)")
    else:
        lines.append("Sampling:    0 forward calls captured (check Probe -> KSampler -> after_sample wiring!)")

    lines.append(
        f"Layers:      {len(session.probes)} hooked patched modules | "
        f"Skeleton: {len(session.skeleton_keys)} Linear/Conv | "
        f"Unmatched: {len(session.unmatched_keys)}"
    )
    lines.append(
        f"Overhead:    {session.total_hook_time_sec * 1000.0:.1f} ms total "
        f"({(session.total_hook_time_sec * 1000.0 / max(1, num_steps)):.2f} ms/call) | "
        f"Hook errors: {session.hook_errors}"
    )

    lines.append("")
    lines.append(f"--- Dynamic Distribution ({metric_label}) ---")
    lines.append(
        f"Min: {stats['min']:.4f}{unit} | Median: {stats['median']:.4f}{unit} | "
        f"P95: {stats['p95']:.4f}{unit} | Max: {stats['max']:.4f}{unit}"
    )
    total_cells = max(1, stats["total_cells"])
    unused_total = stats["missing_cells"] + stats["zero_cells"]
    pct_unused = 100.0 * unused_total / total_cells
    lines.append(
        f"Cells:       Active={stats['active_cells']} | Zeroed={stats['zero_cells']} | "
        f"Missing={stats['missing_cells']} | Total={stats['total_cells']} ({pct_unused:.1f}% white)"
    )

    # Top-10 Hottest Tensors dynamically
    active_entries = [e for e in all_entries if e["status"] == "active"]
    active_entries.sort(key=lambda e: e[metric_key], reverse=True)

    lines.append("")
    lines.append("--- Top-10 Hottest Tensors (Live Activation Impact) ---")
    if not active_entries:
        lines.append("  (no active measurements captured)")
    else:
        for idx, e in enumerate(active_entries[:10], start=1):
            lines.append(
                f"{idx:2d}. {e['key']:<36} | "
                f"Rel={e['rel_mean']:6.2f}% (peak {e['rel_max']:6.2f}%) | "
                f"E/M/L={e['early_rel']:5.2f}/{e['mid_rel']:5.2f}/{e['late_rel']:5.2f}% | "
                f"dRMS={e['delta_rms']:.5f}"
            )

    # Diffusion Timeline Profile (Mean Rel% per captured forward call)
    lines.append("")
    lines.append("--- Diffusion Timeline (Mean LoRA Rel Impact % per Step) ---")
    if num_steps == 0:
        lines.append("  (no steps captured)")
    else:
        max_step_rel = max(session.step_mean_rel) if session.step_mean_rel else 0.0
        peak_step = int(np.argmax(session.step_mean_rel)) if max_step_rel > 0 else -1
        bar_len = 16
        stride = 1 if num_steps <= 40 else max(1, num_steps // 30)
        for s_idx in range(0, num_steps, stride):
            t_val = session.step_timesteps[s_idx]
            m_rel = session.step_mean_rel[s_idx]
            pk_rel = session.step_max_rel[s_idx]
            frac = (m_rel / max_step_rel) if max_step_rel > 0 else 0.0
            filled = int(round(frac * bar_len))
            bar = "#" * filled + "." * (bar_len - filled)
            peak_tag = "  <-- PEAK STEP" if s_idx == peak_step else ""
            lines.append(
                f"call_{s_idx:02d} (t={t_val:7.3g}) | [{bar}] | "
                f"mean={m_rel:6.2f}% | max={pk_rel:6.2f}%{peak_tag}"
            )

    # Block Profile
    lines.append("")
    lines.append(f"--- Block Profile (Mean {metric_label} per Row) ---")
    if not rows:
        lines.append("  (no rows)")
    else:
        max_mean = max((r["mean"] for r in rows), default=0.0)
        peak_row_id = max(rows, key=lambda r: r["mean"])["id"] if max_mean > 0 else None
        max_lbl_len = max(len(r["label"]) for r in rows)
        bar_len = 16
        for r in rows:
            frac = (r["mean"] / max_mean) if max_mean > 0 else 0.0
            filled = int(round(frac * bar_len))
            bar = "#" * filled + "." * (bar_len - filled)
            peak_tag = "  <-- PEAK" if (r["id"] == peak_row_id and r["mean"] > 0) else ""
            lines.append(
                f"{r['label']:<{max_lbl_len}} | [{bar}] | "
                f"{r['mean']:8.4f}{unit} ({r['active_count']:2d}/{r['total_count']:2d} active){peak_tag}"
            )

    # Diagnostics & Warnings
    lines.append("")
    lines.append("--- Diagnostics & Warnings ---")
    warnings_found = False

    if len(session.probes) == 0:
        warnings_found = True
        lines.append(
            "- No active LoRA patches were hooked. Check that a LoRA is applied to MODEL "
            "or connected to the Probe's lora pin with non-zero lora_strength."
        )
    elif num_steps == 0:
        warnings_found = True
        lines.append(
            "- No diffusion steps were recorded. Ensure the MODEL output from "
            "Trolljump LoRA Dynamic Probe is connected to your KSampler, and its LATENT "
            "output is wired into after_sample."
        )

    if session.unmatched_keys:
        warnings_found = True
        sample = ", ".join(session.unmatched_keys[:5])
        lines.append(f"- Patched keys not found in diffusion_model modules ({len(session.unmatched_keys)}): {sample}")

    if session.hook_errors > 0:
        warnings_found = True
        lines.append(f"- Encountered {session.hook_errors} non-fatal hook evaluation error(s).")

    zero_rows = [r["label"] for r in rows if r["active_count"] == 0]
    if zero_rows and num_steps > 0:
        warnings_found = True
        preview = ", ".join(zero_rows[:12])
        more = f" (+{len(zero_rows) - 12} more)" if len(zero_rows) > 12 else ""
        lines.append(f"- Inactive / unpatched rows ({len(zero_rows)}): {preview}{more}")

    if not warnings_found:
        lines.append("- Clean dynamic profile. All hooked modules fired and detached safely.")

    return "\n".join(lines)


class LoRA_Dynamic_Scanner:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "profile_session": ("LORA_PROFILE_SESSION",),
                "after_sample": ("LATENT",),
                "metric": (
                    list(_DYN_METRIC_MAP.keys()),
                    {"default": "Rel Impact Mean (%)"},
                ),
                "scale_mode": (
                    ["Logarithmic", "Linear", "Percentile (98%)"],
                    {"default": "Logarithmic"},
                ),
                "cell_size": (
                    "INT",
                    {"default": 28, "min": 12, "max": 96, "step": 2},
                ),
            }
        }

    RETURN_TYPES = ("HEATMAP_DATA", "IMAGE", "STRING")
    RETURN_NAMES = ("heatmap", "image", "log")
    FUNCTION = "collect_profile"
    OUTPUT_NODE = True
    CATEGORY = "advanced/loaders/Trolljump"

    def collect_profile(
        self,
        profile_session: LoRAProfileSession,
        after_sample,
        metric: str,
        scale_mode: str,
        cell_size: int,
    ):
        t0 = time.perf_counter()
        metric_key = _DYN_METRIC_MAP.get(metric, "rel_mean")
        num_steps = len(profile_session.step_timesteps)
        early_rng, mid_rng, late_rng = _phase_ranges(num_steps)

        # Aggregate per-layer metrics across all captured forward calls
        entries = {}
        for clean_k, probe in profile_session.probes.items():
            hist = profile_session.layer_history.get(clean_k, [])
            if hist:
                rels = [h[1] for h in hist]
                drms = [h[2] for h in hist]
                abss = [h[3] for h in hist]

                early_vals = [h[1] for h in hist if early_rng[0] <= h[0] < early_rng[1]]
                mid_vals = [h[1] for h in hist if mid_rng[0] <= h[0] < mid_rng[1]]
                late_vals = [h[1] for h in hist if late_rng[0] <= h[0] < late_rng[1]]

                rel_mean = float(np.mean(rels))
                rel_max = float(np.max(rels))
                delta_rms = float(np.mean(drms))
                abs_norm = float(np.mean(abss))
                early_rel = float(np.mean(early_vals)) if early_vals else 0.0
                mid_rel = float(np.mean(mid_vals)) if mid_vals else 0.0
                late_rel = float(np.mean(late_vals)) if late_vals else 0.0
                status = "active" if (rel_max > 1e-9 or abs_norm > 1e-12) else "zero"
            else:
                rel_mean = rel_max = delta_rms = abs_norm = 0.0
                early_rel = mid_rel = late_rel = 0.0
                status = "zero"

            entries[clean_k] = {
                "key": clean_k,
                "status": status,
                "rel_mean": rel_mean,
                "rel_max": rel_max,
                "delta_rms": delta_rms,
                "abs_norm": abs_norm,
                "early_rel": early_rel,
                "mid_rel": mid_rel,
                "late_rel": late_rel,
                "steps_fired": len(hist),
                "rank": probe["rank"],
                "alpha": probe["alpha"],
                "scale": probe["scale"],
                "shape": probe["shape"],
                "patch_type": probe["patch_type"],
                "patch_count": probe["patch_count"],
            }

        # Build unified 2D grid (patched layers + unpatched model skeleton)
        all_keys = set(entries.keys()) | set(profile_session.skeleton_keys)
        row_meta = {}
        col_set = set()
        coord_map = {}

        for k in all_keys:
            group, row_label, row_sort_key, col_label = _parse_arch_coords(k)
            if row_label not in row_meta:
                row_meta[row_label] = (group, row_sort_key)
            col_set.add(col_label)

            if k in entries:
                prev = coord_map.get((row_label, col_label))
                if prev is None or prev["status"] == "missing" or entries[k][metric_key] > prev[metric_key]:
                    coord_map[(row_label, col_label)] = entries[k]
            else:
                if (row_label, col_label) not in coord_map:
                    coord_map[(row_label, col_label)] = {
                        "key": k,
                        "status": "missing",
                        "rel_mean": 0.0,
                        "rel_max": 0.0,
                        "delta_rms": 0.0,
                        "abs_norm": 0.0,
                        "early_rel": 0.0,
                        "mid_rel": 0.0,
                        "late_rel": 0.0,
                        "steps_fired": 0,
                        "rank": None,
                        "alpha": None,
                        "scale": None,
                        "shape": None,
                        "patch_type": "none",
                        "patch_count": 0,
                    }

        sorted_row_labels = sorted(row_meta.keys(), key=lambda rl: row_meta[rl][1])
        sorted_col_labels = sorted(col_set)

        # Normalize strictly positive metric values across active cells
        active_coords = []
        active_raw_vals = []
        for r_idx, rl in enumerate(sorted_row_labels):
            for c_idx, cl in enumerate(sorted_col_labels):
                info = coord_map.get((rl, cl))
                if info is not None and info["status"] == "active" and float(info[metric_key]) > 0.0:
                    active_coords.append((r_idx, c_idx))
                    active_raw_vals.append(float(info[metric_key]))

        norm_list, scale_low, scale_high = _normalize_values(active_raw_vals, scale_mode)
        norm_lookup = {coord: norm_val for coord, norm_val in zip(active_coords, norm_list)}

        cells_matrix = []
        rows_out = []
        active_cells = 0
        zero_cells = 0
        missing_cells = 0

        for r_idx, rl in enumerate(sorted_row_labels):
            row_cells = []
            row_vals = []
            row_active = 0

            for c_idx, cl in enumerate(sorted_col_labels):
                info = coord_map.get((rl, cl))
                if info is None:
                    missing_cells += 1
                    row_cells.append({
                        "status": "missing",
                        "value": 0.0,
                        "norm": 0.0,
                        "rel_mean": 0.0,
                        "rel_max": 0.0,
                        "delta_rms": 0.0,
                        "abs_norm": 0.0,
                        "early_rel": 0.0,
                        "mid_rel": 0.0,
                        "late_rel": 0.0,
                        "steps_fired": 0,
                        "rank": None,
                        "alpha": None,
                        "scale": None,
                        "shape": None,
                        "key": f"{rl}.{cl}",
                        "patch_type": "none",
                        "patch_count": 0,
                    })
                else:
                    status = info["status"]
                    val = float(info[metric_key])
                    if status == "active" and val > 0.0:
                        active_cells += 1
                        row_active += 1
                        row_vals.append(val)
                        norm_val = float(norm_lookup.get((r_idx, c_idx), 0.0))
                        cell_status = "active"
                    elif status in ("zero", "active"):
                        zero_cells += 1
                        norm_val = 0.0
                        cell_status = "zero"
                    else:
                        missing_cells += 1
                        norm_val = 0.0
                        cell_status = "missing"

                    row_cells.append({
                        "status": cell_status,
                        "value": val,
                        "norm": norm_val,
                        "rel_mean": float(info["rel_mean"]),
                        "rel_max": float(info["rel_max"]),
                        "delta_rms": float(info["delta_rms"]),
                        "abs_norm": float(info["abs_norm"]),
                        "early_rel": float(info["early_rel"]),
                        "mid_rel": float(info["mid_rel"]),
                        "late_rel": float(info["late_rel"]),
                        "steps_fired": int(info["steps_fired"]),
                        "rank": info["rank"],
                        "alpha": info["alpha"],
                        "scale": info["scale"],
                        "shape": info["shape"],
                        "key": info["key"],
                        "patch_type": info["patch_type"],
                        "patch_count": info["patch_count"],
                    })

            cells_matrix.append(row_cells)
            grp_name, sort_key = row_meta[rl]
            rows_out.append({
                "id": rl,
                "label": rl,
                "group": grp_name,
                "index": int(sort_key[2]),
                "mean": float(np.mean(row_vals)) if row_vals else 0.0,
                "max": float(np.max(row_vals)) if row_vals else 0.0,
                "active_count": row_active,
                "total_count": len(sorted_col_labels),
            })

        cols_out = [
            {
                "id": cl,
                "label": cl,
                "group": cl.split(".")[0] if "." in cl else "other",
            }
            for cl in sorted_col_labels
        ]

        if active_raw_vals:
            arr_vals = np.asarray(active_raw_vals, dtype=np.float64)
            v_min = float(arr_vals.min())
            v_med = float(np.median(arr_vals))
            v_p95 = float(np.percentile(arr_vals, 95))
            v_max = float(arr_vals.max())
        else:
            v_min = v_med = v_p95 = v_max = 0.0

        total_cells = len(rows_out) * len(cols_out)
        unit = "%" if metric_key in ("rel_mean", "rel_max", "early_rel", "mid_rel", "late_rel") else ""

        title = f"Trolljump LoRA Dynamic Profiler | {metric}"
        subtitle = (
            f"{profile_session.source_desc} | Calls: {num_steps} | "
            f"Scale: {scale_mode} | Range: {v_min:.3g}{unit} .. {v_max:.3g}{unit}"
        )

        heatmap_data = {
            "version": 1,
            "tool": "dynamic_profiler",
            "title": title,
            "subtitle": subtitle,
            "source": profile_session.source_desc,
            "metric": metric,
            "metric_key": metric_key,
            "metric_options": _DYN_METRIC_OPTIONS,
            "scale_mode": scale_mode,
            "rows": rows_out,
            "cols": cols_out,
            "cells": cells_matrix,
            "stats": {
                "min": v_min,
                "median": v_med,
                "p95": v_p95,
                "max": v_max,
                "scale_low": scale_low,
                "scale_high": scale_high,
                "active_cells": active_cells,
                "zero_cells": zero_cells,
                "missing_cells": missing_cells,
                "total_cells": total_cells,
                "captured_calls": num_steps,
                "hook_time_sec": profile_session.total_hook_time_sec,
                "report_time_sec": time.perf_counter() - t0,
            },
        }

        image_tensor = _render_heatmap_image(heatmap_data, cell_size=cell_size)
        log_text = _build_dynamic_report(
            session=profile_session,
            metric_label=metric,
            metric_key=metric_key,
            scale_mode=scale_mode,
            heatmap_data=heatmap_data,
            all_entries=list(entries.values()),
        )

        # Print exact same report to server console
        _safe_console_print(log_text)

        # Mark session consumed so the next KSampler run starts with fresh counters
        profile_session.consumed = True

        return (heatmap_data, image_tensor, log_text)