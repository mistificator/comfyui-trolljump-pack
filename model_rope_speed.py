import math
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .model_arch_detector import (
    ARCH_MINIMAX_H3,
    ARCH_WAN,
    ModelArchInfo,
    detect_model_architecture,
    unwrap_model,
)


ROPE_SPEED_MODEL_CHOICES: List[str] = [
    "Auto",
    "MiniMax H3",
    "Wan 2.1 / 2.2",
    "Generic 3D RoPE (EmbedND)",
]

SCALING_MODE_CHOICES: List[str] = [
    "yarn",
    "linear",
]

MINIMAX_SCOPE_CHOICES: List[str] = [
    "video_only",
    "video_and_cond_only",
    "video_and_audio",
]

ANCHOR_MODE_CHOICES: List[str] = [
    "start",
    "center",
]

# Segment kinds in MiniMax H3 PackedLayout that must NEVER be temporally scaled
_MINIMAX_PROTECTED_KINDS = {
    "text",
    "txt",
    "prompt",
    "ref_img",
    "ref_image",
    "ref_video",
    "ref_audio",
    "reference",
}


# =============================================================================
# Sigma Window & YaRN Ramp Helpers
# =============================================================================

def _extract_current_sigma(
    timestep: Any,
    transformer_options: Optional[Dict[str, Any]],
) -> Optional[float]:
    if isinstance(transformer_options, dict):
        sigmas = transformer_options.get("sigmas")
        if isinstance(sigmas, torch.Tensor) and sigmas.numel() > 0:
            return float(sigmas.reshape(-1)[0].detach().item())
        if isinstance(sigmas, (int, float)):
            return float(sigmas)

    if isinstance(timestep, torch.Tensor) and timestep.numel() > 0:
        return float(timestep.reshape(-1)[0].detach().item())
    if isinstance(timestep, (int, float)):
        return float(timestep)
    return None


def _compute_sigma_bounds(
    base_model: Any,
    start_percent: float,
    end_percent: float,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Converts [start_percent, end_percent] in [0..1] to (sigma_start, sigma_end)
    where sigma_start >= sigma_end during reverse diffusion.
    """
    if start_percent <= 0.0 and end_percent >= 1.0:
        return None, None

    ms = getattr(base_model, "model_sampling", None)
    if ms is None or not hasattr(ms, "percent_to_sigma"):
        return None, None

    try:
        s_start = float(ms.percent_to_sigma(max(0.0, min(1.0, float(start_percent)))))
        s_end = float(ms.percent_to_sigma(max(0.0, min(1.0, float(end_percent)))))
        if s_start < s_end:
            s_start, s_end = s_end, s_start
        return s_start, s_end
    except Exception:
        return None, None


def _compute_yarn_gamma(
    u: torch.Tensor,
    keep_high: float,
    full_low: float,
) -> torch.Tensor:
    """
    Smooth cosine YaRN ramp gamma(u) in [0, 1] over normalized log-frequency index u in [0, 1],
    where u = 0 is the highest temporal frequency (local frame/VAE chunk continuity -> kept at 1.0x)
    and u = 1 is the lowest temporal frequency (global clip pacing -> scaled to speed_factor).
    """
    a = max(0.0, min(1.0, float(keep_high)))
    b = max(0.0, min(1.0, float(full_low)))

    if b <= a + 1e-6:
        # Clean step cutoff when full_low <= keep_high
        return (u >= a).to(dtype=u.dtype)

    ramp = torch.clamp((u - a) / (b - a), 0.0, 1.0)
    gamma = 0.5 * (1.0 - torch.cos(ramp * math.pi))
    gamma = torch.where(u <= a, torch.zeros_like(gamma), gamma)
    gamma = torch.where(u >= b, torch.ones_like(gamma), gamma)
    return gamma


def _summarize_yarn_bands(gamma_t: torch.Tensor) -> Tuple[int, int, int]:
    """Returns (n_kept_1x, n_ramped, n_full_speed) for diagnostic logging."""
    n_kept = int((gamma_t <= 1e-6).sum().item())
    n_full = int((gamma_t >= 1.0 - 1e-6).sum().item())
    n_ramp = int(gamma_t.numel()) - n_kept - n_full
    return n_kept, n_ramp, n_full


# =============================================================================
# Temporal Coordinate Scaling Helpers
# =============================================================================

def _scale_1d_time_values(
    t_vals: torch.Tensor,
    speed_factor: float,
    anchor_mode: str,
    external_anchor: Optional[float] = None,
) -> Tuple[torch.Tensor, float, float, float, float]:
    """
    Scales a 1D tensor of temporal coordinates around t_anchor.
    Returns (scaled_t, orig_min, orig_max, new_min, new_max).
    """
    orig_dtype = t_vals.dtype
    tf = t_vals.to(dtype=torch.float64)
    t_min = float(tf.min().item())
    t_max = float(tf.max().item())

    if external_anchor is not None:
        anchor = float(external_anchor)
    elif anchor_mode == "center":
        anchor = 0.5 * (t_min + t_max)
    else:
        anchor = t_min

    scaled = anchor + (tf - anchor) * float(speed_factor)
    new_min = float(scaled.min().item())
    new_max = float(scaled.max().item())

    out_dtype = orig_dtype if orig_dtype.is_floating_point else torch.float32
    return scaled.to(dtype=out_dtype), t_min, t_max, new_min, new_max


def _classify_minimax_rows_fallback(
    pos: torch.Tensor,
    scope: str,
) -> Tuple[torch.Tensor, List[str]]:
    """
    Geometry-based fallback row classifier for MiniMax H3 [S, 3] (t, h, w) position_ids
    when PackedLayout.segments is unavailable (e.g., custom forks).
    Never selects text tokens (diagonal t == h == w) or negative-time references (t < 0).
    """
    p = pos.to(dtype=torch.float64)
    t, h, w = p[:, 0], p[:, 1], p[:, 2]

    non_neg = t >= -1e-6
    is_diag_text = (torch.abs(t - h) < 1e-4) & (torch.abs(t - w) < 1e-4)
    is_zero_hw = (torch.abs(h) < 1e-4) & (torch.abs(w) < 1e-4)

    visual_non_corner = non_neg & (~is_diag_text) & (~is_zero_hw)
    video_mask = visual_non_corner.clone()

    if bool(visual_non_corner.any()):
        vis_t_vals = torch.unique(torch.round(t[visual_non_corner] * 1000.0))
        t_rounded = torch.round(t * 1000.0)
        is_vis_corner = non_neg & is_zero_hw & torch.isin(t_rounded, vis_t_vals)
        video_mask = video_mask | is_vis_corner

    audio_mask = non_neg & (~video_mask) & (~is_diag_text) & is_zero_hw
    labels: List[str] = []

    if scope == "video_and_audio":
        mask = video_mask | audio_mask
        if bool(video_mask.any()):
            labels.append("video(geo)")
        if bool(audio_mask.any()):
            labels.append("audio(geo)")
    else:
        mask = video_mask
        if bool(video_mask.any()):
            labels.append("video(geo)")

    return mask, labels


def _scale_minimax_position_ids(
    position_ids: torch.Tensor,
    segments: Optional[List[Tuple[int, int, str]]],
    speed_factor: float,
    minimax_scope: str,
    anchor_mode: str,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Returns a cloned [S, 3] position_ids tensor with only the requested temporal
    segments scaled along axis 0 (time), leaving text, ref_img, ref_audio, and (h, w) intact.
    """
    if position_ids.ndim != 2 or position_ids.shape[-1] < 3 or position_ids.shape[0] == 0:
        return position_ids, {"scaled_rows": 0, "segments": [], "note": "unexpected shape"}

    out_dtype = position_ids.dtype if position_ids.is_floating_point() else torch.float32
    pos_out = position_ids.detach().to(dtype=out_dtype).clone()
    total_rows = int(pos_out.shape[0])

    valid_segments: Optional[List[Tuple[int, int, str]]] = None
    if segments and isinstance(segments, (list, tuple)):
        max_end = 0
        ok = True
        parsed: List[Tuple[int, int, str]] = []
        for seg in segments:
            if not isinstance(seg, (list, tuple)) or len(seg) < 3:
                ok = False
                break
            s_i, e_i, kind = int(seg[0]), int(seg[1]), str(seg[2]).lower()
            if s_i < 0 or e_i < s_i or e_i > total_rows:
                ok = False
                break
            max_end = max(max_end, e_i)
            parsed.append((s_i, e_i, kind))
        if ok and max_end == total_rows:
            valid_segments = parsed

    scaled_kinds: List[str] = []
    scaled_rows = 0
    report_orig_min: Optional[float] = None
    report_orig_max: Optional[float] = None
    report_new_min: Optional[float] = None
    report_new_max: Optional[float] = None

    if valid_segments is not None:
        video_anchor: Optional[float] = None
        for s_i, e_i, kind in valid_segments:
            if e_i > s_i and ("video" in kind) and ("ref" not in kind):
                vt = pos_out[s_i:e_i, 0].to(dtype=torch.float64)
                video_anchor = (
                    0.5 * (float(vt.min().item()) + float(vt.max().item()))
                    if anchor_mode == "center"
                    else float(vt.min().item())
                )
                break

        for s_i, e_i, kind in valid_segments:
            if e_i <= s_i:
                continue
            if kind in _MINIMAX_PROTECTED_KINDS or "ref" in kind or "text" in kind:
                continue

            is_video = ("video" in kind)
            is_vis_cond = (kind == "cond")
            is_audio = ("audio" in kind)

            should_scale = False
            if minimax_scope == "video_and_audio":
                should_scale = is_video or is_vis_cond or is_audio
            elif minimax_scope == "video_and_cond_only":
                should_scale = is_video or is_vis_cond
            else:  # video_only
                should_scale = is_video

            if not should_scale:
                continue

            seg_t = pos_out[s_i:e_i, 0]
            use_anchor = video_anchor
            if is_audio and video_anchor is not None:
                a_min = float(seg_t.min().item())
                if a_min < video_anchor - 1e-3:
                    use_anchor = None

            scaled_t, o_min, o_max, n_min, n_max = _scale_1d_time_values(
                seg_t,
                speed_factor=speed_factor,
                anchor_mode=anchor_mode,
                external_anchor=use_anchor,
            )
            pos_out[s_i:e_i, 0] = scaled_t
            scaled_rows += (e_i - s_i)
            scaled_kinds.append(f"{kind}[{s_i}:{e_i}]")

            if is_video or report_orig_min is None:
                report_orig_min, report_orig_max = o_min, o_max
                report_new_min, report_new_max = n_min, n_max

        return pos_out, {
            "mode": "PackedLayout.segments",
            "scaled_rows": scaled_rows,
            "total_rows": total_rows,
            "segments": scaled_kinds,
            "orig_range": (report_orig_min, report_orig_max),
            "new_range": (report_new_min, report_new_max),
        }

    mask, geo_labels = _classify_minimax_rows_fallback(pos_out, minimax_scope)
    if bool(mask.any()):
        scaled_t, o_min, o_max, n_min, n_max = _scale_1d_time_values(
            pos_out[mask, 0],
            speed_factor=speed_factor,
            anchor_mode=anchor_mode,
        )
        pos_out[mask, 0] = scaled_t
        scaled_rows = int(mask.sum().item())
        report_orig_min, report_orig_max = o_min, o_max
        report_new_min, report_new_max = n_min, n_max

    return pos_out, {
        "mode": "geometry_fallback",
        "scaled_rows": scaled_rows,
        "total_rows": total_rows,
        "segments": geo_labels,
        "orig_range": (report_orig_min, report_orig_max),
        "new_range": (report_new_min, report_new_max),
    }


def _blend_minimax_angles_yarn(
    angles_orig: torch.Tensor,
    angles_scaled: torch.Tensor,
    yarn_keep_high: float,
    yarn_full_low: float,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Applies exact YaRN frequency-band scaling to MiniMax H3 raw RoPE angles [S, 96].
    Because MiniMaxH3Model.rope_freqs returns raw rotation angles before cos/sin
    (rope_rotation_table), blending (1 - gamma_k) * phi_orig + gamma_k * phi_scaled
    gives exact unit-circle rotations at per-band speed s_k = 1 + gamma_k * (s - 1),
    automatically discovering temporal columns and their log-frequency order.
    """
    if (
        not isinstance(angles_orig, torch.Tensor)
        or not isinstance(angles_scaled, torch.Tensor)
        or angles_orig.shape != angles_scaled.shape
        or angles_orig.ndim != 2
        or not angles_orig.is_floating_point()
    ):
        return angles_scaled, {"yarn_applied": False, "reason": "non-2D/non-float rope output"}

    diff_f32 = angles_scaled.to(dtype=torch.float32) - angles_orig.to(dtype=torch.float32)
    col_diff = diff_f32.abs().amax(dim=0).to(dtype=torch.float64)  # [D_half]
    max_diff = float(col_diff.max().item()) if col_diff.numel() > 0 else 0.0

    if max_diff <= 1e-12:
        return angles_orig, {"yarn_applied": False, "reason": "zero temporal diff"}

    thresh = max(1e-12, max_diff * 1e-9)
    t_indices = torch.nonzero(col_diff > thresh, as_tuple=False).squeeze(-1)
    n_bands = int(t_indices.numel())
    if n_bands == 0:
        return angles_orig, {"yarn_applied": False, "reason": "no temporal bands detected"}

    # Normalized log-frequency index u in [0, 1]: 0 = highest freq, 1 = lowest freq
    log_f = torch.log(col_diff[t_indices])
    log_max = log_f.max()
    log_min = log_f.min()
    span = float((log_max - log_min).item())
    if span > 1e-9:
        u = (log_max - log_f) / span
    else:
        u = torch.ones_like(log_f)

    gamma_t = _compute_yarn_gamma(u, yarn_keep_high, yarn_full_low)
    n_kept, n_ramp, n_full = _summarize_yarn_bands(gamma_t)

    gamma_full = torch.zeros(angles_orig.shape[-1], dtype=torch.float32, device=angles_orig.device)
    gamma_full[t_indices] = gamma_t.to(dtype=torch.float32)

    # Exact linear blend in raw angle space -> unit-norm cos/sin in rope_rotation_table
    angles_out = (
        angles_orig.to(dtype=torch.float32) + diff_f32 * gamma_full.unsqueeze(0)
    ).to(dtype=angles_orig.dtype)

    return angles_out, {
        "yarn_applied": True,
        "n_bands": n_bands,
        "n_kept": n_kept,
        "n_ramp": n_ramp,
        "n_full": n_full,
    }


def _scale_embednd_ids(
    ids: torch.Tensor,
    speed_factor: float,
    anchor_mode: str,
    temporal_axis: int = 0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Scales the temporal axis of 3D RoPE ids linearly (Wan / Generic EmbedND)."""
    if not isinstance(ids, torch.Tensor) or ids.ndim < 2 or ids.shape[-1] <= temporal_axis:
        return ids, {"scaled_rows": 0, "note": "unexpected ids shape"}

    out_dtype = ids.dtype if ids.is_floating_point() else torch.float32
    ids_out = ids.detach().to(dtype=out_dtype).clone()

    t_slice = ids_out[..., temporal_axis]
    t_flat = t_slice.reshape(-1)
    if t_flat.numel() == 0:
        return ids_out, {"scaled_rows": 0, "note": "empty ids"}

    scaled_flat, o_min, o_max, n_min, n_max = _scale_1d_time_values(
        t_flat,
        speed_factor=speed_factor,
        anchor_mode=anchor_mode,
    )
    ids_out[..., temporal_axis] = scaled_flat.reshape_as(t_slice)

    return ids_out, {
        "mode": f"EmbedND(axis={temporal_axis})",
        "scaled_rows": int(t_flat.numel()),
        "shape": tuple(ids_out.shape),
        "orig_range": (o_min, o_max),
        "new_range": (n_min, n_max),
    }


def _apply_yarn_embednd_output(
    rope_mod: nn.Module,
    ids: torch.Tensor,
    rope_out: torch.Tensor,
    speed_factor: float,
    anchor_mode: str,
    yarn_keep_high: float,
    yarn_full_low: float,
    temporal_axis: int = 0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Replaces ONLY the temporal frequency slice of EmbedND's rotation matrix output
    with exact per-band YaRN rotation matrices [cos, -sin; sin, cos].
    Supports standard ComfyUI EmbedND shapes [B, 1, L, D_half, 2, 2] and [B, L, D_half, 2, 2].
    """
    axes_dim = getattr(rope_mod, "axes_dim", None)
    theta = getattr(rope_mod, "theta", None)
    if (
        axes_dim is None
        or theta is None
        or len(axes_dim) <= temporal_axis
        or not isinstance(rope_out, torch.Tensor)
        or rope_out.ndim not in (5, 6)
        or tuple(rope_out.shape[-2:]) != (2, 2)
    ):
        return rope_out, {"yarn_applied": False, "reason": "incompatible EmbedND layout"}

    d_t = int(axes_dim[temporal_axis])
    n_bands = d_t // 2
    if n_bands <= 0 or rope_out.shape[-3] < n_bands:
        return rope_out, {"yarn_applied": False, "reason": "invalid temporal axes_dim"}

    # Offset along D_half in case temporal_axis > 0
    band_offset = sum(int(axes_dim[i]) // 2 for i in range(temporal_axis))

    dev = rope_out.device
    t_orig = ids[..., temporal_axis].detach().to(device=dev, dtype=torch.float64)
    if t_orig.numel() == 0:
        return rope_out, {"yarn_applied": False, "reason": "empty temporal ids"}

    o_min = float(t_orig.min().item())
    o_max = float(t_orig.max().item())
    anchor = 0.5 * (o_min + o_max) if anchor_mode == "center" else o_min

    # Exact ComfyUI flux/math.py frequency schedule
    scale_idx = torch.linspace(0.0, (d_t - 2) / float(d_t), steps=n_bands, dtype=torch.float64, device=dev)
    omega = 1.0 / (float(theta) ** scale_idx)  # [n_bands]

    u = (
        torch.linspace(0.0, 1.0, steps=n_bands, dtype=torch.float64, device=dev)
        if n_bands > 1
        else torch.ones(1, dtype=torch.float64, device=dev)
    )
    gamma_t = _compute_yarn_gamma(u, yarn_keep_high, yarn_full_low)
    n_kept, n_ramp, n_full = _summarize_yarn_bands(gamma_t)

    band_speeds = 1.0 + gamma_t * (float(speed_factor) - 1.0)  # [n_bands]
    t_eff = anchor + (t_orig.unsqueeze(-1) - anchor) * band_speeds  # [..., L, n_bands]
    angles = t_eff * omega  # [..., L, n_bands]

    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    rot = torch.stack([cos_a, -sin_a, sin_a, cos_a], dim=-1).reshape(*angles.shape, 2, 2)

    if rope_out.ndim == 6 and rot.ndim == 5:
        rot = rot.unsqueeze(1)  # [B, 1, L, n_bands, 2, 2]

    if tuple(rot.shape[:-3]) != tuple(rope_out.shape[:-3]):
        return rope_out, {"yarn_applied": False, "reason": f"shape mismatch {tuple(rot.shape)} vs {tuple(rope_out.shape)}"}

    out_new = rope_out.clone()
    out_new[..., band_offset : band_offset + n_bands, :, :] = rot.to(dtype=rope_out.dtype)

    n_min = anchor + (o_min - anchor) * float(speed_factor)
    n_max = anchor + (o_max - anchor) * float(speed_factor)
    return out_new, {
        "yarn_applied": True,
        "shape": tuple(out_new.shape),
        "orig_range": (o_min, o_max),
        "new_range": (n_min, n_max),
        "n_bands": n_bands,
        "n_kept": n_kept,
        "n_ramp": n_ramp,
        "n_full": n_full,
    }


# =============================================================================
# Main ComfyUI Node: Trolljump Temporal RoPE Speed
# =============================================================================

class Model_RoPE_Speed:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "model_type": (ROPE_SPEED_MODEL_CHOICES, {"default": "Auto"}),
                "scaling_mode": (SCALING_MODE_CHOICES, {"default": "yarn"}),
                "speed_factor": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 0.10,
                        "max": 8.0,
                        "step": 0.05,
                        "round": 0.01,
                    },
                ),
                "yarn_keep_high": (
                    "FLOAT",
                    {
                        "default": 0.10,
                        "min": 0.0,
                        "max": 0.95,
                        "step": 0.05,
                        "round": 0.01,
                    },
                ),
                "yarn_full_low": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.05,
                        "max": 1.0,
                        "step": 0.05,
                        "round": 0.01,
                    },
                ),
                "start_percent": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "round": 0.01,
                    },
                ),
                "end_percent": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "round": 0.01,
                    },
                ),
                "minimax_scope": (
                    MINIMAX_SCOPE_CHOICES,
                    {"default": "video_only"},
                ),
                "anchor_mode": (
                    ANCHOR_MODE_CHOICES,
                    {"default": "start"},
                ),
            },
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "log")
    FUNCTION = "apply_rope_speed"
    CATEGORY = "advanced/loaders/Trolljump"

    def apply_rope_speed(
        self,
        model,
        model_type: str,
        scaling_mode: str,
        speed_factor: float,
        yarn_keep_high: float,
        yarn_full_low: float,
        start_percent: float,
        end_percent: float,
        minimax_scope: str,
        anchor_mode: str,
    ):
        log_lines: List[str] = []

        def _log(msg: str):
            print(f"[Trolljump RoPE Speed] {msg}")
            log_lines.append(msg)

        # 1. Resolve architecture via shared detector
        override_arg = "Auto" if model_type == "Generic 3D RoPE (EmbedND)" else model_type
        arch_info: ModelArchInfo = detect_model_architecture(model, override=override_arg)
        base_model, dm, _ = unwrap_model(model)
        if dm is None:
            raise RuntimeError("Could not unwrap diffusion_model from input MODEL.")

        if model_type == "Generic 3D RoPE (EmbedND)":
            backend = "embednd"
        elif arch_info.arch_id == ARCH_MINIMAX_H3 or hasattr(dm, "rope_freqs"):
            backend = "minimax_h3"
        elif arch_info.arch_id == ARCH_WAN or hasattr(dm, "rope_embedder"):
            backend = "embednd"
        else:
            backend = "unsupported"

        if abs(float(speed_factor) - 1.0) < 1e-4:
            _log(
                f"Bypass (speed_factor=1.00x) | Arch: {arch_info.display_name} [{arch_info.arch_id}] | "
                f"No RoPE modification attached."
            )
            return (model, "\n".join(log_lines))

        if backend == "unsupported":
            raise RuntimeError(
                f"Temporal RoPE Speed requires a 3D video RoPE model (MiniMax H3 with .rope_freqs or "
                f"Wan/DiT with .rope_embedder). Detected '{arch_info.display_name}' ({type(dm).__name__})."
            )

        if backend == "minimax_h3" and not (hasattr(dm, "rope_freqs") or hasattr(dm, "_rope")):
            raise RuntimeError(
                f"MiniMax H3 backend expected .rope_freqs or ._rope on {type(dm).__name__}, "
                f"but neither attribute was found."
            )

        if backend == "embednd" and not hasattr(dm, "rope_embedder"):
            raise RuntimeError(
                f"EmbedND backend expected .rope_embedder on {type(dm).__name__}, but it was not found."
            )

        sigma_start, sigma_end = _compute_sigma_bounds(base_model, start_percent, end_percent)
        patched_model = model.clone()

        # Preserve any existing model_function_wrapper (e.g., TeaCache, LoRA_Dynamic_Probe)
        prev_wrapper = patched_model.model_options.get("model_function_wrapper", None)

        runtime_state: Dict[str, Any] = {
            "logged_once": False,
            "calls": 0,
        }

        def _is_sigma_active(cur_sigma: Optional[float]) -> bool:
            if sigma_start is None or sigma_end is None or cur_sigma is None:
                return True
            eps = 1e-5
            return (sigma_end - eps) <= cur_sigma <= (sigma_start + eps)

        def _call_downstream(model_function, params):
            if callable(prev_wrapper):
                return prev_wrapper(model_function, params)
            return model_function(params.get("input"), params.get("timestep"), **params.get("c", {}))

        # ---------------------------------------------------------------------
        # Wrapper A: MiniMax H3 (PackedLayout + rope_freqs / _rope)
        # ---------------------------------------------------------------------
        if backend == "minimax_h3":
            rope_attr = "rope_freqs" if hasattr(dm, "rope_freqs") else "_rope"
            dm_module = sys.modules.get(type(dm).__module__)
            packed_layout_cls = getattr(dm_module, "PackedLayout", None) if dm_module is not None else None

            def _minimax_wrapper(model_function, params):
                t_in = params.get("timestep")
                c_in = params.get("c", {})
                t_opts = c_in.get("transformer_options", {}) if isinstance(c_in, dict) else {}

                cur_sigma = _extract_current_sigma(t_in, t_opts)
                if not _is_sigma_active(cur_sigma):
                    return _call_downstream(model_function, params)

                step_ctx: Dict[str, Any] = {"segments": None}
                orig_rope_fn = getattr(dm, rope_attr)
                orig_layout_init = getattr(packed_layout_cls, "__init__", None) if packed_layout_cls is not None else None
                orig_run_blocks = getattr(dm, "_run_blocks", None)

                if packed_layout_cls is not None and callable(orig_layout_init):
                    def _wrapped_layout_init(self_layout, *args, **kwargs):
                        orig_layout_init(self_layout, *args, **kwargs)
                        segs = getattr(self_layout, "segments", None)
                        if segs is not None:
                            step_ctx["segments"] = segs

                    packed_layout_cls.__init__ = _wrapped_layout_init

                if callable(orig_run_blocks):
                    def _wrapped_run_blocks(*args, **kwargs):
                        for a in args:
                            segs = getattr(a, "segments", None)
                            if segs is not None:
                                step_ctx["segments"] = segs
                                break
                        if step_ctx["segments"] is None:
                            for v in kwargs.values():
                                segs = getattr(v, "segments", None)
                                if segs is not None:
                                    step_ctx["segments"] = segs
                                    break
                        return orig_run_blocks(*args, **kwargs)

                    setattr(dm, "_run_blocks", _wrapped_run_blocks)

                def _wrapped_rope_fn(*args, **kwargs):
                    pos = None
                    pos_in_kwargs = False
                    if len(args) >= 1 and isinstance(args[0], torch.Tensor):
                        pos = args[0]
                    elif isinstance(kwargs.get("position_ids"), torch.Tensor):
                        pos = kwargs["position_ids"]
                        pos_in_kwargs = True

                    if pos is None:
                        return orig_rope_fn(*args, **kwargs)

                    scaled_pos, info = _scale_minimax_position_ids(
                        position_ids=pos,
                        segments=step_ctx["segments"],
                        speed_factor=float(speed_factor),
                        minimax_scope=minimax_scope,
                        anchor_mode=anchor_mode,
                    )

                    if pos_in_kwargs:
                        scaled_args = args
                        scaled_kwargs = dict(kwargs)
                        scaled_kwargs["position_ids"] = scaled_pos
                    else:
                        scaled_args = (scaled_pos,) + args[1:]
                        scaled_kwargs = kwargs

                    yarn_info: Dict[str, Any] = {}
                    if scaling_mode == "yarn" and info.get("scaled_rows", 0) > 0:
                        out_orig = orig_rope_fn(*args, **kwargs)
                        out_scaled = orig_rope_fn(*scaled_args, **scaled_kwargs)
                        result, yarn_info = _blend_minimax_angles_yarn(
                            angles_orig=out_orig,
                            angles_scaled=out_scaled,
                            yarn_keep_high=yarn_keep_high,
                            yarn_full_low=yarn_full_low,
                        )
                    else:
                        result = orig_rope_fn(*scaled_args, **scaled_kwargs)

                    runtime_state["calls"] += 1
                    if not runtime_state["logged_once"]:
                        runtime_state["logged_once"] = True
                        o_rng = info.get("orig_range", (None, None))
                        n_rng = info.get("new_range", (None, None))
                        if o_rng[0] is not None and n_rng[0] is not None:
                            rng_str = f"t: [{o_rng[0]:.2f}..{o_rng[1]:.2f}] -> [{n_rng[0]:.2f}..{n_rng[1]:.2f}]"
                        else:
                            rng_str = "t: n/a"

                        if scaling_mode == "yarn" and yarn_info.get("yarn_applied"):
                            mode_str = (
                                f"YaRN({yarn_info['n_bands']}b: "
                                f"keep={yarn_info['n_kept']}@1.0x, "
                                f"ramp={yarn_info['n_ramp']}, "
                                f"full={yarn_info['n_full']}@{speed_factor:.2f}x)"
                            )
                        elif scaling_mode == "yarn":
                            mode_str = f"YaRN->linear fallback ({yarn_info.get('reason', 'n/a')})"
                        else:
                            mode_str = f"linear({speed_factor:.2f}x)"

                        print(
                            f"[Trolljump RoPE Speed] Fired on MiniMax H3 (.{rope_attr}, {info.get('mode')}) | "
                            f"{mode_str} | rows={info.get('scaled_rows')}/{info.get('total_rows')} | "
                            f"segments={info.get('segments')} | {rng_str}"
                        )

                    return result

                setattr(dm, rope_attr, _wrapped_rope_fn)
                try:
                    return _call_downstream(model_function, params)
                finally:
                    setattr(dm, rope_attr, orig_rope_fn)
                    if callable(orig_run_blocks):
                        setattr(dm, "_run_blocks", orig_run_blocks)
                    if packed_layout_cls is not None and callable(orig_layout_init):
                        packed_layout_cls.__init__ = orig_layout_init

            patched_model.set_model_unet_function_wrapper(_minimax_wrapper)

            _log(f"Architecture: {arch_info.summary()}")
            if scaling_mode == "yarn":
                _log(
                    f"Backend: MiniMax H3 (.{rope_attr}) | mode=YaRN (keep_high={yarn_keep_high:.2f}, "
                    f"full_low={yarn_full_low:.2f}) | speed={speed_factor:.2f}x | scope={minimax_scope} | "
                    f"anchor={anchor_mode} | window=[{start_percent:.2f}..{end_percent:.2f}]"
                )
            else:
                _log(
                    f"Backend: MiniMax H3 (.{rope_attr}) | mode=linear | speed={speed_factor:.2f}x | "
                    f"scope={minimax_scope} | anchor={anchor_mode} | window=[{start_percent:.2f}..{end_percent:.2f}]"
                )
            if minimax_scope == "video_and_audio":
                _log(
                    "Note: minimax_scope='video_and_audio' stretches H3's 40Hz audio tick spacing. "
                    "If video stutters or drops frames, switch to 'video_only'."
                )
            if prev_wrapper is not None:
                _log("Chained cleanly with existing model_function_wrapper.")

        # ---------------------------------------------------------------------
        # Wrapper B: Wan 2.1 / 2.2 & Generic 3D EmbedND DiTs
        # ---------------------------------------------------------------------
        else:
            rope_mod = dm.rope_embedder

            def _embednd_wrapper(model_function, params):
                t_in = params.get("timestep")
                c_in = params.get("c", {})
                t_opts = c_in.get("transformer_options", {}) if isinstance(c_in, dict) else {}

                cur_sigma = _extract_current_sigma(t_in, t_opts)
                if not _is_sigma_active(cur_sigma):
                    return _call_downstream(model_function, params)

                if scaling_mode == "yarn":
                    def _post_hook(module, hook_args, hook_out):
                        if len(hook_args) >= 1 and isinstance(hook_args[0], torch.Tensor):
                            out_new, info = _apply_yarn_embednd_output(
                                rope_mod=module,
                                ids=hook_args[0],
                                rope_out=hook_out,
                                speed_factor=float(speed_factor),
                                anchor_mode=anchor_mode,
                                yarn_keep_high=yarn_keep_high,
                                yarn_full_low=yarn_full_low,
                                temporal_axis=0,
                            )
                            runtime_state["calls"] += 1
                            if not runtime_state["logged_once"]:
                                runtime_state["logged_once"] = True
                                if info.get("yarn_applied"):
                                    o_rng = info.get("orig_range", (None, None))
                                    n_rng = info.get("new_range", (None, None))
                                    rng_str = f"t: [{o_rng[0]:.2f}..{o_rng[1]:.2f}] -> [{n_rng[0]:.2f}..{n_rng[1]:.2f}]"
                                    print(
                                        f"[Trolljump RoPE Speed] Fired on {arch_info.display_name} (.rope_embedder) | "
                                        f"YaRN({info['n_bands']}b: keep={info['n_kept']}@1.0x, "
                                        f"ramp={info['n_ramp']}, full={info['n_full']}@{speed_factor:.2f}x) | "
                                        f"out={info.get('shape')} | {rng_str}"
                                    )
                                else:
                                    print(
                                        f"[Trolljump RoPE Speed] YaRN skipped on {arch_info.display_name} "
                                        f"({info.get('reason')}); switch scaling_mode to 'linear'."
                                    )
                            return out_new
                        return hook_out

                    handle = rope_mod.register_forward_hook(_post_hook)
                else:
                    def _pre_hook(module, hook_args):
                        if len(hook_args) >= 1 and isinstance(hook_args[0], torch.Tensor):
                            scaled_ids, info = _scale_embednd_ids(
                                ids=hook_args[0],
                                speed_factor=float(speed_factor),
                                anchor_mode=anchor_mode,
                                temporal_axis=0,
                            )
                            runtime_state["calls"] += 1
                            if not runtime_state["logged_once"]:
                                runtime_state["logged_once"] = True
                                o_rng = info.get("orig_range", (None, None))
                                n_rng = info.get("new_range", (None, None))
                                rng_str = (
                                    f"t: [{o_rng[0]:.2f}..{o_rng[1]:.2f}] -> [{n_rng[0]:.2f}..{n_rng[1]:.2f}]"
                                    if (o_rng[0] is not None and n_rng[0] is not None)
                                    else "t: n/a"
                                )
                                print(
                                    f"[Trolljump RoPE Speed] Fired on {arch_info.display_name} (.rope_embedder) | "
                                    f"linear({speed_factor:.2f}x) | ids={info.get('shape')} | {rng_str}"
                                )
                            return (scaled_ids,) + hook_args[1:]
                        return hook_args

                    handle = rope_mod.register_forward_pre_hook(_pre_hook)

                try:
                    return _call_downstream(model_function, params)
                finally:
                    handle.remove()

            patched_model.set_model_unet_function_wrapper(_embednd_wrapper)

            _log(f"Architecture: {arch_info.summary()}")
            if scaling_mode == "yarn":
                _log(
                    f"Backend: EmbedND (.rope_embedder, axis=0) | mode=YaRN (keep_high={yarn_keep_high:.2f}, "
                    f"full_low={yarn_full_low:.2f}) | speed={speed_factor:.2f}x | anchor={anchor_mode} | "
                    f"window=[{start_percent:.2f}..{end_percent:.2f}]"
                )
            else:
                _log(
                    f"Backend: EmbedND (.rope_embedder, axis=0) | mode=linear | speed={speed_factor:.2f}x | "
                    f"anchor={anchor_mode} | window=[{start_percent:.2f}..{end_percent:.2f}]"
                )
            if arch_info.arch_id == ARCH_WAN:
                _log(
                    "Wan 2.2 MoE tip: attach to both High-Noise and Low-Noise models for full effect, "
                    "or High-Noise only to accelerate global motion while keeping Low-Noise detail native."
                )
            if prev_wrapper is not None:
                _log("Chained cleanly with existing model_function_wrapper.")

        return (patched_model, "\n".join(log_lines))