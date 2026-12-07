import collections
import math
import os
import re
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import comfy.lora
import comfy.utils
import folder_paths


# ---------------------------------------------------------------------------
# Color & Normalization Helpers
# ---------------------------------------------------------------------------

def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _value_to_rgb(norm: float, status: str) -> tuple[int, int, int]:
    """Maps normalized intensity [0..1] to RGB: White (unused/zero), Green -> Yellow -> Red."""
    if status != "active":
        return (255, 255, 255)

    t = max(0.0, min(1.0, float(norm)))
    # 3-stop gradient: Green (#22C55E) -> Yellow (#FACC15) -> Red (#EF4444)
    c_green = (34, 197, 94)
    c_yellow = (250, 204, 21)
    c_red = (239, 68, 68)

    if t <= 0.5:
        u = t * 2.0
        return (
            int(round(_lerp(c_green[0], c_yellow[0], u))),
            int(round(_lerp(c_green[1], c_yellow[1], u))),
            int(round(_lerp(c_green[2], c_yellow[2], u))),
        )
    else:
        u = (t - 0.5) * 2.0
        return (
            int(round(_lerp(c_yellow[0], c_red[0], u))),
            int(round(_lerp(c_yellow[1], c_red[1], u))),
            int(round(_lerp(c_yellow[2], c_red[2], u))),
        )


def _normalize_values(values: list[float], scale_mode: str) -> tuple[list[float], float, float]:
    """Normalizes strictly positive values to [0..1] and returns (norms, low_bound, high_bound)."""
    if not values:
        return [], 0.0, 0.0

    arr = np.asarray(values, dtype=np.float64)
    v_min = float(arr.min())
    v_max = float(arr.max())

    if scale_mode == "Linear":
        if v_max <= v_min + 1e-18:
            return [1.0] * len(values), v_min, v_max
        norms = np.clip((arr - v_min) / (v_max - v_min), 0.0, 1.0)
        return norms.tolist(), v_min, v_max

    if scale_mode == "Percentile (98%)":
        p_low = float(np.percentile(arr, 2))
        p_high = float(np.percentile(arr, 98))
        if p_high <= p_low + 1e-18:
            p_low, p_high = v_min, v_max
        if p_high <= p_low + 1e-18:
            return [1.0] * len(values), p_low, p_high
        norms = np.clip((arr - p_low) / (p_high - p_low), 0.0, 1.0)
        return norms.tolist(), p_low, p_high

    # Default: Logarithmic
    eps = 1e-12
    log_arr = np.log10(np.maximum(arr, eps))
    l_min = float(log_arr.min())
    l_max = float(log_arr.max())
    if l_max <= l_min + 1e-18:
        return [1.0] * len(values), v_min, v_max
    norms = np.clip((log_arr - l_min) / (l_max - l_min), 0.0, 1.0)
    return norms.tolist(), v_min, v_max


# ---------------------------------------------------------------------------
# Fast Exact Low-Rank Math (No Full Delta-W Materialization)
# ---------------------------------------------------------------------------

def _flatten_lora_pair(
    up: torch.Tensor,
    down: torch.Tensor,
    mid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Converts LoRA (up, down, optional mid) tensors into 2D float32 matrices B (m, r) and A (r, n)."""
    up_f = up.detach().to(device="cpu", dtype=torch.float32)
    down_f = down.detach().to(device="cpu", dtype=torch.float32)

    if mid is not None and isinstance(mid, torch.Tensor):
        mid_f = mid.detach().to(device="cpu", dtype=torch.float32)
        # Tucker LoCon: up (out, r_out, 1, 1), mid (r_out, r_in, kh, kw), down (r_in, in, 1, 1)
        if up_f.ndim == 4 and mid_f.ndim == 4 and down_f.ndim == 4:
            u2 = up_f.reshape(up_f.shape[0], up_f.shape[1])
            d2 = down_f.reshape(down_f.shape[0], down_f.shape[1])
            # Fold mid into A_eff: (r_out, in * kh * kw)
            m_perm = mid_f.permute(0, 2, 3, 1)  # (r_out, kh, kw, r_in)
            a_eff = torch.matmul(m_perm, d2)     # (r_out, kh, kw, in)
            a_eff = a_eff.permute(0, 3, 1, 2).reshape(mid_f.shape[0], -1)
            return u2, a_eff

    if up_f.ndim == 2 and down_f.ndim == 2:
        return up_f, down_f

    if up_f.ndim > 2:
        # Conv LoRA: up is (out_c, r, ...), down is (r, in_c, ...)
        r = up_f.shape[1]
        b_mat = up_f.reshape(up_f.shape[0], -1)
        a_mat = down_f.reshape(r, -1)
        if b_mat.shape[1] == a_mat.shape[0]:
            return b_mat, a_mat

    # Generic fallback reshape
    b_mat = up_f.reshape(up_f.shape[0], -1)
    a_mat = down_f.reshape(down_f.shape[0], -1)
    return b_mat, a_mat


def _compute_lowrank_metrics(
    b_mat: torch.Tensor,
    a_mat: torch.Tensor,
    scale: float = 1.0,
) -> tuple[float, float, float]:
    """
    Computes exact (rms, frobenius, spectral) for delta_W = scale * (B @ A)
    using only O(r^2) operations without forming the full m x n matrix.
    """
    abs_scale = abs(float(scale))
    if abs_scale < 1e-12 or b_mat.numel() == 0 or a_mat.numel() == 0:
        return 0.0, 0.0, 0.0

    if b_mat.shape[1] != a_mat.shape[0]:
        return 0.0, 0.0, 0.0

    m = b_mat.shape[0]
    n = a_mat.shape[1]
    numel = max(1, m * n)

    # Exact Frobenius norm: sqrt(trace((B^T B) (A A^T)))
    gram_b = torch.matmul(b_mat.T, b_mat)  # (r, r)
    gram_a = torch.matmul(a_mat, a_mat.T)  # (r, r)
    frob_sq = float(torch.sum(gram_b * gram_a).item())
    frob = abs_scale * math.sqrt(max(0.0, frob_sq))
    rms = frob / math.sqrt(float(numel))

    # Exact Spectral norm (sigma_1): QR(B) and QR(A^T), then svdvals(R_B @ R_A^T)
    spectral = 0.0
    if frob > 0.0:
        try:
            _, r_b = torch.linalg.qr(b_mat, mode="reduced")
            _, r_a = torch.linalg.qr(a_mat.T, mode="reduced")
            core = torch.matmul(r_b, r_a.T)
            svals = torch.linalg.svdvals(core)
            spectral = abs_scale * float(svals[0].item()) if svals.numel() > 0 else 0.0
        except Exception:
            # Safe fallback: upper bound by Frobenius norm
            spectral = frob

    return rms, frob, spectral


def _compute_dense_metrics(delta: torch.Tensor, scale: float = 1.0) -> tuple[float, float, float]:
    """Computes (rms, frobenius, spectral) for a dense diff tensor."""
    abs_scale = abs(float(scale))
    if abs_scale < 1e-12 or delta.numel() == 0:
        return 0.0, 0.0, 0.0

    t = delta.detach().to(device="cpu", dtype=torch.float32)
    frob = abs_scale * float(torch.linalg.norm(t).item())
    rms = frob / math.sqrt(float(t.numel()))

    if frob == 0.0:
        return 0.0, 0.0, 0.0

    if t.ndim == 1:
        spectral = frob
    else:
        mat = t.reshape(t.shape[0], -1)
        if min(mat.shape) <= 128:
            try:
                svals = torch.linalg.svdvals(mat)
                spectral = abs_scale * float(svals[0].item())
            except Exception:
                spectral = frob
        else:
            # Fast deterministic power iteration for large dense matrices on CPU
            g = torch.Generator(device="cpu")
            g.manual_seed(0)
            v = torch.randn(mat.shape[1], generator=g, dtype=torch.float32)
            v_norm = torch.linalg.norm(v)
            if v_norm > 0:
                v = v / v_norm
            sigma = 0.0
            for _ in range(16):
                u = torch.mv(mat, v)
                u_norm = torch.linalg.norm(u)
                if u_norm < 1e-12:
                    sigma = 0.0
                    break
                u = u / u_norm
                v = torch.mv(mat.T, u)
                v_norm = torch.linalg.norm(v)
                if v_norm < 1e-12:
                    sigma = 0.0
                    break
                sigma = float(v_norm.item())
                v = v / v_norm
            spectral = abs_scale * sigma

    return rms, frob, spectral


# ---------------------------------------------------------------------------
# Architecture Key Parsing (Rows x Columns)
# ---------------------------------------------------------------------------

_STRIP_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "base_model.model.",
    "model.model.",
    "transformer.",
    "unet.",
)

_TE_PREFIX_RE = re.compile(
    r"^(lora_te\d*|text_encoders?\.\w+|text_encoder_?\d*|text_model|clip_[a-z0-9]+)[._](.+)$",
    re.IGNORECASE,
)

_BLOCK_PATTERNS = (
    # Match nested prefix + block container + numeric index + submodule
    re.compile(
        r"^(?:(?P<prefix>[a-zA-Z0-9_.-]+?)\.)?"
        r"(?P<btype>transformer_blocks|double_blocks|single_blocks|joint_blocks|"
        r"layerwise_blocks|refiner_blocks|noise_refiner|context_refiner|"
        r"down_blocks|up_blocks|enc_blocks|dec_blocks|blocks|layers|blk)"
        r"[._](?P<idx>\d+)[._](?P<submod>.+)$",
        re.IGNORECASE,
    ),
    # Generic dot-bounded numeric layer fallback (e.g., h.12.attn.c_proj)
    re.compile(
        r"^(?P<btype>[a-zA-Z0-9_.-]+?)\.(?P<idx>\d+)\.(?P<submod>.+)$",
        re.IGNORECASE,
    ),
)


def _clean_base_key(key: str) -> str:
    """Strips common model wrapper prefixes and trailing .weight/.bias suffixes."""
    k = key.strip()
    changed = True
    while changed:
        changed = False
        for pref in _STRIP_PREFIXES:
            if k.startswith(pref):
                k = k[len(pref):]
                changed = True
    for suff in (".weight", ".bias"):
        if k.endswith(suff):
            k = k[: -len(suff)]
    return k


def _normalize_kohya_key(key: str) -> str:
    """Converts flat Kohya underscore keys (e.g. lora_unet_double_blocks_0_...) into dotted paths."""
    if not key.startswith("lora_unet_"):
        return key
    body = key[len("lora_unet_"):]
    # Replace known block markers with dots for cleaner parsing
    body = re.sub(
        r"(double_blocks|single_blocks|joint_blocks|transformer_blocks|down_blocks|up_blocks|mid_block|blocks|layers)_(\d+)_",
        r"\1.\2.",
        body,
    )
    body = re.sub(r"_(attentions|resnets|downsamplers|upsamplers)_(\d+)_", r".\1.\2.", body)
    body = re.sub(r"_(attn\d?|ff|mlp|img_attn|txt_attn|img_mlp|txt_mlp|mod|norm\d?)_", r".\1.", body)
    return body


def _parse_arch_coords(raw_key: str) -> tuple[str, str, tuple, str]:
    """
    Maps a normalized tensor base key into:
        (group_name, row_label, row_sort_key, col_label)
    """
    key = _normalize_kohya_key(_clean_base_key(raw_key))

    # Separate text encoder keys cleanly so they do not collide with diffusion blocks
    te_prefix = ""
    te_match = _TE_PREFIX_RE.match(key)
    if te_match:
        te_prefix = te_match.group(1)
        key = te_match.group(2)

    for pattern in _BLOCK_PATTERNS:
        m = pattern.match(key)
        if m:
            gd = m.groupdict()
            prefix = (gd.get("prefix") or "").strip(".")
            btype = gd["btype"]
            idx = int(gd["idx"])
            submod = gd["submod"].strip(".")

            # Compact common verbose suffixes in group names while keeping them readable
            short_btype = btype
            if prefix:
                group = f"{prefix}.{short_btype}"
            else:
                group = short_btype

            if te_prefix:
                group = f"{te_prefix}.{group}"

            # Group priority: main transformer/diffusion blocks first, extra blocks after, TE last
            if te_prefix:
                group_priority = 3
            elif group in ("blocks", "layers", "double_blocks", "single_blocks", "joint_blocks", "transformer_blocks"):
                group_priority = 0
            else:
                group_priority = 1

            row_label = f"{group}.{idx:02d}"
            row_sort_key = (group_priority, group, idx, row_label)
            return group, row_label, row_sort_key, submod

    # Non-block / standalone tensors (embeddings, projections, final layers)
    parts = key.split(".")
    if len(parts) >= 2:
        row_head = parts[0]
        submod = ".".join(parts[1:])
    else:
        row_head = "other"
        submod = key

    group = f"{te_prefix}.{row_head}" if te_prefix else f"other.{row_head}"
    row_label = f"{te_prefix}.{row_head}" if te_prefix else row_head
    group_priority = 4 if te_prefix else 2
    row_sort_key = (group_priority, group, 0, row_label)
    return group, row_label, row_sort_key, submod


# ---------------------------------------------------------------------------
# LoRA Extraction from LORA_MODEL / File / ModelPatcher
# ---------------------------------------------------------------------------

_LORA_SUFFIX_RULES = (
    (".lora_up.weight", "up"),
    (".lora_down.weight", "down"),
    (".lora_mid.weight", "mid"),
    (".lora_B.default.weight", "up"),
    (".lora_A.default.weight", "down"),
    (".lora_B.weight", "up"),
    (".lora_A.weight", "down"),
    (".lora.up.weight", "up"),
    (".lora.down.weight", "down"),
    (".lora_linear_layer.up.weight", "up"),
    (".lora_linear_layer.down.weight", "down"),
    (".alpha", "alpha"),
    (".dora_scale", "dora_scale"),
    (".diff", "diff"),
    (".diff_b", "diff_b"),
)


def _canonicalize_with_keymap(base_key: str, key_map: dict[str, str]) -> str:
    """Attempts to map a LoRA base key into the connected model's canonical key namespace."""
    if not key_map:
        return base_key
    if base_key in key_map:
        return key_map[base_key]
    prefixed = f"diffusion_model.{base_key}"
    if prefixed in key_map:
        return key_map[prefixed]
    if base_key.startswith("lora_unet_"):
        if base_key in key_map:
            return key_map[base_key]
    return base_key


def _extract_from_state_dict(
    lora_sd: dict,
    key_map: dict[str, str],
) -> tuple[dict[str, dict], dict]:
    """
    Parses a raw LoRA state dict (LORA_MODEL or loaded .safetensors) and computes per-layer metrics.
    Returns (layer_entries_by_clean_key, diagnostics_dict).
    """
    grouped = collections.defaultdict(dict)
    skipped_non_tensor = 0
    unrecognized_keys = []

    for raw_k, val in lora_sd.items():
        if not isinstance(val, torch.Tensor):
            skipped_non_tensor += 1
            continue

        matched_role = None
        base_k = None
        for suffix, role in _LORA_SUFFIX_RULES:
            if raw_k.endswith(suffix):
                matched_role = role
                base_k = raw_k[: -len(suffix)]
                break

        if matched_role is None:
            unrecognized_keys.append(raw_k)
            continue

        canon_k = _canonicalize_with_keymap(base_k, key_map)
        clean_k = _clean_base_key(canon_k)
        grouped[clean_k][matched_role] = val
        grouped[clean_k].setdefault("raw_base", canon_k)

    entries = {}
    unpaired_keys = []
    ranks_counter = collections.Counter()
    alpha_info = []
    implicit_alpha_count = 0

    for clean_k, parts in grouped.items():
        if "up" in parts and "down" in parts:
            up = parts["up"]
            down = parts["down"]
            mid = parts.get("mid")
            b_mat, a_mat = _flatten_lora_pair(up, down, mid)
            rank = int(b_mat.shape[1])
            ranks_counter[rank] += 1

            alpha_tensor = parts.get("alpha")
            if alpha_tensor is not None:
                alpha_val = float(alpha_tensor.detach().cpu().item())
                scale = alpha_val / float(max(1, rank))
                alpha_info.append((alpha_val, scale))
            else:
                alpha_val = float(rank)
                scale = 1.0
                implicit_alpha_count += 1

            rms, frob, spectral = _compute_lowrank_metrics(b_mat, a_mat, scale=scale)
            status = "active" if frob > 1e-12 else "zero"
            entries[clean_k] = {
                "key": clean_k,
                "status": status,
                "rms": rms,
                "frobenius": frob,
                "spectral": spectral,
                "rank": rank,
                "alpha": alpha_val,
                "scale": scale,
                "shape": [int(b_mat.shape[0]), int(a_mat.shape[1])],
                "patch_type": "locon" if mid is not None else "lora",
                "patch_count": 1,
            }
        elif "diff" in parts:
            diff_t = parts["diff"]
            rms, frob, spectral = _compute_dense_metrics(diff_t, scale=1.0)
            status = "active" if frob > 1e-12 else "zero"
            shape = [int(d) for d in diff_t.shape]
            entries[clean_k] = {
                "key": clean_k,
                "status": status,
                "rms": rms,
                "frobenius": frob,
                "spectral": spectral,
                "rank": None,
                "alpha": None,
                "scale": 1.0,
                "shape": shape,
                "patch_type": "diff",
                "patch_count": 1,
            }
        else:
            unpaired_keys.append(clean_k)

    diagnostics = {
        "raw_keys": len(lora_sd),
        "paired_layers": len(entries),
        "skipped_non_tensor": skipped_non_tensor,
        "unrecognized_keys": unrecognized_keys,
        "unpaired_keys": unpaired_keys,
        "ranks_counter": ranks_counter,
        "alpha_info": alpha_info,
        "implicit_alpha_count": implicit_alpha_count,
    }
    return entries, diagnostics


def _unpack_model_patch_item(patch_obj) -> tuple[str, tuple | None]:
    """
    Unpacks a ComfyUI ModelPatcher patch value (supports modern LoRAAdapter objects
    as well as legacy tuple formats).
    """
    # Modern ComfyUI WeightAdapter objects (e.g., LoRAAdapter, LoHaAdapter, LoKrAdapter)
    if hasattr(patch_obj, "weights"):
        cls_name = type(patch_obj).__name__.lower()
        weights = patch_obj.weights
        if "lora" in cls_name and not "glora" in cls_name:
            return "lora", weights
        return cls_name, weights

    if isinstance(patch_obj, tuple) and len(patch_obj) >= 2 and isinstance(patch_obj[0], str):
        return patch_obj[0].lower(), patch_obj[1]

    return "unknown", None


def _extract_from_model_patches(model) -> tuple[dict[str, dict], dict]:
    """Extracts and evaluates all active patches attached to a ComfyUI ModelPatcher."""
    patches_dict = getattr(model, "patches", {}) or {}
    entries = {}
    ranks_counter = collections.Counter()
    alpha_info = []
    implicit_alpha_count = 0
    unsupported_patches = []
    total_patch_items = 0

    for raw_key, patch_list in patches_dict.items():
        if isinstance(raw_key, tuple):
            key_str = raw_key[0] if (len(raw_key) > 0 and isinstance(raw_key[0], str)) else str(raw_key)
        else:
            key_str = str(raw_key)

        clean_k = _clean_base_key(key_str)
        if not patch_list:
            continue

        lora_factors = []
        dense_deltas = []
        last_alpha = None
        last_scale = None
        patch_types = set()

        for item in patch_list:
            total_patch_items += 1
            if not isinstance(item, tuple) or len(item) < 2:
                continue

            strength_patch = float(item[0])
            patch_obj = item[1]
            strength_model = float(item[2]) if len(item) >= 3 and item[2] is not None else 1.0
            eff_strength = strength_patch * strength_model

            ptype, pdata = _unpack_model_patch_item(patch_obj)
            patch_types.add(ptype)

            if ptype == "lora" and isinstance(pdata, tuple) and len(pdata) >= 2:
                up = pdata[0]
                down = pdata[1]
                alpha = pdata[2] if len(pdata) > 2 else None
                mid = pdata[3] if len(pdata) > 3 else None

                if not (isinstance(up, torch.Tensor) and isinstance(down, torch.Tensor)):
                    unsupported_patches.append(f"{clean_k} ({ptype})")
                    continue

                b_mat, a_mat = _flatten_lora_pair(up, down, mid)
                rank = int(b_mat.shape[1])
                ranks_counter[rank] += 1

                if alpha is not None:
                    alpha_val = float(alpha.detach().cpu().item()) if isinstance(alpha, torch.Tensor) else float(alpha)
                    scale = eff_strength * (alpha_val / float(max(1, rank)))
                    alpha_info.append((alpha_val, scale))
                else:
                    alpha_val = float(rank)
                    scale = eff_strength
                    implicit_alpha_count += 1

                last_alpha = alpha_val
                last_scale = scale
                lora_factors.append((b_mat, a_mat, scale, rank))

            elif ptype == "diff" and pdata is not None:
                diff_t = pdata[0] if isinstance(pdata, (tuple, list)) else pdata
                if isinstance(diff_t, torch.Tensor):
                    dense_deltas.append((diff_t, eff_strength))
                else:
                    unsupported_patches.append(f"{clean_k} ({ptype})")
            else:
                unsupported_patches.append(f"{clean_k} ({ptype})")

        # Combine patches on the same key accurately
        if lora_factors and not dense_deltas:
            # Check if all low-rank patches share the same outer (m, n) dimensions
            m0, n0 = lora_factors[0][0].shape[0], lora_factors[0][1].shape[1]
            same_shape = all(b.shape[0] == m0 and a.shape[1] == n0 for b, a, _, _ in lora_factors)

            if len(lora_factors) == 1:
                b_mat, a_mat, scale, rank = lora_factors[0]
                rms, frob, spectral = _compute_lowrank_metrics(b_mat, a_mat, scale=scale)
                total_rank = rank
            elif same_shape:
                # Exact sum via rank concatenation: sum_i (s_i B_i A_i) = [s_i B_i] @ [A_i]
                b_cat = torch.cat([b * s for b, _, s, _ in lora_factors], dim=1)
                a_cat = torch.cat([a for _, a, _, _ in lora_factors], dim=0)
                rms, frob, spectral = _compute_lowrank_metrics(b_cat, a_cat, scale=1.0)
                total_rank = int(b_cat.shape[1])
            else:
                # Incompatible shapes (e.g., sliced/offset patches): aggregate by root-sum-square
                frob_sq_sum = 0.0
                spec_sum = 0.0
                max_numel = 1
                total_rank = 0
                for b, a, s, r in lora_factors:
                    _, fr, sp = _compute_lowrank_metrics(b, a, scale=s)
                    frob_sq_sum += fr * fr
                    spec_sum += sp
                    max_numel = max(max_numel, b.shape[0] * a.shape[1])
                    total_rank += r
                frob = math.sqrt(frob_sq_sum)
                rms = frob / math.sqrt(float(max_numel))
                spectral = spec_sum

            status = "active" if frob > 1e-12 else "zero"
            entries[clean_k] = {
                "key": clean_k,
                "status": status,
                "rms": rms,
                "frobenius": frob,
                "spectral": spectral,
                "rank": total_rank,
                "alpha": last_alpha,
                "scale": last_scale,
                "shape": [int(m0), int(n0)],
                "patch_type": "multi" if len(lora_factors) > 1 else "lora",
                "patch_count": len(lora_factors),
            }
        elif dense_deltas:
            # Sum dense diff tensors (plus any lora deltas if mixed)
            base_diff = sum(
                dt.detach().to(device="cpu", dtype=torch.float32) * sc
                for dt, sc in dense_deltas
            )
            for b, a, s, _ in lora_factors:
                try:
                    delta_l = (b @ a).reshape(base_diff.shape) * s
                    base_diff = base_diff + delta_l
                except Exception:
                    pass
            rms, frob, spectral = _compute_dense_metrics(base_diff, scale=1.0)
            status = "active" if frob > 1e-12 else "zero"
            entries[clean_k] = {
                "key": clean_k,
                "status": status,
                "rms": rms,
                "frobenius": frob,
                "spectral": spectral,
                "rank": None,
                "alpha": None,
                "scale": 1.0,
                "shape": [int(d) for d in base_diff.shape],
                "patch_type": "mixed" if lora_factors else "diff",
                "patch_count": len(dense_deltas) + len(lora_factors),
            }

    diagnostics = {
        "raw_keys": total_patch_items,
        "paired_layers": len(entries),
        "skipped_non_tensor": 0,
        "unrecognized_keys": unsupported_patches,
        "unpaired_keys": [],
        "ranks_counter": ranks_counter,
        "alpha_info": alpha_info,
        "implicit_alpha_count": implicit_alpha_count,
    }
    return entries, diagnostics


def _extract_model_skeleton(model) -> set[str]:
    """
    Collects all 2D/4D Linear and Conv module keys from model.model.diffusion_model
    without reading or dequantizing tensor data (safe for MXFP8 / NVFP4 / GGML).
    """
    skeleton = set()
    if model is None:
        return skeleton

    try:
        inner = getattr(model, "model", None)
        diff_model = getattr(inner, "diffusion_model", None) if inner is not None else None
        if diff_model is None:
            return skeleton

        target_types = (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)
        for mod_name, mod in diff_model.named_modules():
            if not mod_name:
                continue
            if isinstance(mod, target_types):
                skeleton.add(_clean_base_key(mod_name))
    except Exception:
        pass

    return skeleton


# ---------------------------------------------------------------------------
# Pillow Heatmap Renderer
# ---------------------------------------------------------------------------

def _load_font(size: int, mono: bool = False) -> ImageFont.ImageFont:
    """Loads a readable TrueType font across Windows/Linux/macOS with safe Pillow fallback."""
    if mono:
        candidates = [
            "consola.ttf",
            "DejaVuSansMono.ttf",
            "LiberationMono-Regular.ttf",
            "Courier New.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "C:/Windows/Fonts/consola.ttf",
        ]
    else:
        candidates = [
            "segoeui.ttf",
            "arial.ttf",
            "DejaVuSans.ttf",
            "LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]

    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _render_heatmap_image(heatmap_data: dict, cell_size: int = 28) -> torch.Tensor:
    """Renders the 2D architecture heatmap as a ComfyUI IMAGE tensor [1, H, W, 3]."""
    rows = heatmap_data["rows"]
    cols = heatmap_data["cols"]
    cells = heatmap_data["cells"]
    stats = heatmap_data["stats"]

    bg_color = (24, 26, 32)
    panel_color = (32, 35, 44)
    text_color = (226, 232, 240)
    muted_color = (148, 163, 184)
    grid_border = (45, 51, 65)
    white_border = (203, 213, 225)
    divider_color = (100, 116, 139)

    # Empty placeholder render
    if not rows or not cols:
        img = Image.new("RGB", (760, 180), bg_color)
        draw = ImageDraw.Draw(img)
        f_title = _load_font(18)
        f_sub = _load_font(13)
        draw.text((24, 36), heatmap_data.get("title", "Trolljump LoRA Static Scanner"), fill=text_color, font=f_title)
        draw.text((24, 78), heatmap_data.get("subtitle", "No LoRA tensors found to visualize."), fill=muted_color, font=f_sub)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)

    cell = max(12, int(cell_size))
    gap = 2 if cell >= 18 else 1
    step = cell + gap

    font_title = _load_font(max(15, min(22, int(cell * 0.65))))
    font_sub = _load_font(max(11, min(14, int(cell * 0.45))))
    font_label = _load_font(max(10, min(14, int(cell * 0.46))), mono=True)
    font_small = _load_font(max(9, min(12, int(cell * 0.38))), mono=True)

    # Measure text dimensions on scratch canvas
    scratch = Image.new("RGB", (10, 10))
    sdraw = ImageDraw.Draw(scratch)

    max_row_w = max(_text_size(sdraw, r["label"], font_label)[0] for r in rows)
    max_col_w = max(_text_size(sdraw, c["label"], font_label)[0] for c in cols)
    col_txt_h = max(_text_size(sdraw, c["label"], font_label)[1] for c in cols)

    # Rotated 45-degree column header height and right overhang
    rot_header_h = int(math.ceil((max_col_w + col_txt_h) * 0.72)) + 14
    rot_right_pad = int(math.ceil(max_col_w * 0.72)) + 24

    pad_x = 20
    pad_top = 18
    header_block_h = 56
    legend_h = 68

    # Count group separators so we can reserve extra vertical spacing
    group_breaks = set()
    for r_idx in range(1, len(rows)):
        if rows[r_idx]["group"] != rows[r_idx - 1]["group"]:
            group_breaks.add(r_idx)
    group_gap = max(6, cell // 3)

    left_margin = pad_x + max_row_w + 16
    grid_w = len(cols) * step - gap
    grid_h = len(rows) * step - gap + len(group_breaks) * group_gap

    # Reserve a compact mean bar column on the right of the grid
    mean_col_gap = 18
    mean_bar_w = max(54, min(90, cell * 3))

    title_w, _ = _text_size(sdraw, heatmap_data["title"], font_title)
    sub_w, _ = _text_size(sdraw, heatmap_data["subtitle"], font_sub)

    content_right = left_margin + max(grid_w + mean_col_gap + mean_bar_w + 24, grid_w + rot_right_pad)
    img_w = max(content_right, pad_x * 2 + max(title_w, sub_w) + 20, 560)
    grid_top = pad_top + header_block_h + rot_header_h
    img_h = grid_top + grid_h + 24 + legend_h

    img = Image.new("RGB", (img_w, img_h), bg_color)
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rectangle([0, 0, img_w, pad_top + header_block_h - 6], fill=panel_color)
    draw.text((pad_x, pad_top), heatmap_data["title"], fill=text_color, font=font_title)
    draw.text((pad_x, pad_top + 28), heatmap_data["subtitle"], fill=muted_color, font=font_sub)

    # Rotated column labels (45 deg counter-clockwise)
    for c_idx, col in enumerate(cols):
        lbl = col["label"]
        tw, th = _text_size(sdraw, lbl, font_label)
        txt_img = Image.new("RGBA", (tw + 6, th + 6), (0, 0, 0, 0))
        tdraw = ImageDraw.Draw(txt_img)
        tdraw.text((2, 2), lbl, fill=text_color, font=font_label)
        rot_img = txt_img.rotate(45, expand=True, resample=Image.BICUBIC)

        cx = left_margin + c_idx * step + cell // 2
        paste_x = cx - 4
        paste_y = grid_top - rot_img.height - 6
        img.paste(rot_img, (paste_x, paste_y), rot_img)

    # Label for right-side row mean bars
    mean_x0 = left_margin + grid_w + mean_col_gap
    draw.text((mean_x0, grid_top - col_txt_h - 10), "Row Mean", fill=muted_color, font=font_small)

    # Row mean scaling
    max_row_mean = max((r["mean"] for r in rows), default=0.0)

    # Draw rows & cells
    y_cursor = grid_top
    for r_idx, row in enumerate(rows):
        if r_idx in group_breaks:
            div_y = y_cursor + group_gap // 2 - 1
            draw.line([(pad_x, div_y), (mean_x0 + mean_bar_w, div_y)], fill=divider_color, width=1)
            y_cursor += group_gap

        # Row label (right-aligned)
        lbl = row["label"]
        tw, th = _text_size(sdraw, lbl, font_label)
        lbl_x = left_margin - 12 - tw
        lbl_y = y_cursor + (cell - th) // 2
        draw.text((lbl_x, lbl_y), lbl, fill=text_color, font=font_label)

        # Grid cells
        for c_idx in range(len(cols)):
            cell_info = cells[r_idx][c_idx]
            x0 = left_margin + c_idx * step
            y0 = y_cursor
            x1 = x0 + cell - 1
            y1 = y0 + cell - 1

            status = cell_info["status"] if cell_info is not None else "missing"
            norm = cell_info["norm"] if cell_info is not None else 0.0
            rgb = _value_to_rgb(norm, status)
            outline = white_border if status != "active" else grid_border

            draw.rectangle([x0, y0, x1, y1], fill=rgb, outline=outline)

            # Subtle gray cross inside explicitly zeroed/pruned cells to distinguish from missing
            if status == "zero" and cell >= 16:
                m_pad = max(4, cell // 4)
                draw.line([(x0 + m_pad, y0 + m_pad), (x1 - m_pad, y1 - m_pad)], fill=(180, 190, 204), width=1)
                draw.line([(x1 - m_pad, y0 + m_pad), (x0 + m_pad, y1 - m_pad)], fill=(180, 190, 204), width=1)

        # Compact Row Mean mini bar
        bar_h = max(6, cell - 8)
        bar_y0 = y_cursor + (cell - bar_h) // 2
        draw.rectangle([mean_x0, bar_y0, mean_x0 + mean_bar_w, bar_y0 + bar_h], fill=(40, 44, 56))
        if max_row_mean > 0.0 and row["mean"] > 0.0:
            frac = min(1.0, row["mean"] / max_row_mean)
            fill_w = max(2, int(round(mean_bar_w * frac)))
            bar_rgb = _value_to_rgb(frac, "active")
            draw.rectangle([mean_x0, bar_y0, mean_x0 + fill_w, bar_y0 + bar_h], fill=bar_rgb)

        y_cursor += step

    # Bottom Legend
    leg_y = grid_top + grid_h + 24
    draw.line([(pad_x, leg_y - 8), (img_w - pad_x, leg_y - 8)], fill=grid_border, width=1)

    # White box (Unused / Missing)
    box_s = 16
    draw.rectangle([pad_x, leg_y + 4, pad_x + box_s, leg_y + 4 + box_s], fill=(255, 255, 255), outline=white_border)
    draw.text((pad_x + box_s + 8, leg_y + 5), "Unused / Missing", fill=muted_color, font=font_small)

    # Zeroed box
    z_x = pad_x + 150
    draw.rectangle([z_x, leg_y + 4, z_x + box_s, leg_y + 4 + box_s], fill=(255, 255, 255), outline=white_border)
    draw.line([(z_x + 4, leg_y + 8), (z_x + box_s - 4, leg_y + box_s)], fill=(180, 190, 204), width=1)
    draw.line([(z_x + box_s - 4, leg_y + 8), (z_x + 4, leg_y + box_s)], fill=(180, 190, 204), width=1)
    draw.text((z_x + box_s + 8, leg_y + 5), "Zeroed / Pruned", fill=muted_color, font=font_small)

    # Gradient bar
    grad_x = z_x + 152
    grad_w = max(160, min(320, img_w - grad_x - pad_x - 10))
    grad_h = 16
    for i in range(grad_w):
        t = i / float(max(1, grad_w - 1))
        col_rgb = _value_to_rgb(t, "active")
        draw.line([(grad_x + i, leg_y + 4), (grad_x + i, leg_y + 4 + grad_h)], fill=col_rgb)
    draw.rectangle([grad_x, leg_y + 4, grad_x + grad_w, leg_y + 4 + grad_h], outline=grid_border)

    low_b = stats.get("scale_low", 0.0)
    high_b = stats.get("scale_high", 0.0)
    low_lbl = f"{low_b:.4g}"
    high_lbl = f"{high_b:.4g}"
    mid_lbl = heatmap_data.get("scale_mode", "")

    draw.text((grad_x, leg_y + 24), low_lbl, fill=muted_color, font=font_small)
    mw, _ = _text_size(sdraw, mid_lbl, font_small)
    draw.text((grad_x + (grad_w - mw) // 2, leg_y + 24), mid_lbl, fill=muted_color, font=font_small)
    hw, _ = _text_size(sdraw, high_lbl, font_small)
    draw.text((grad_x + grad_w - hw, leg_y + 24), high_lbl, fill=muted_color, font=font_small)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


# ---------------------------------------------------------------------------
# Human-Readable Report Builder (Text Pin + Console)
# ---------------------------------------------------------------------------

def _build_report_text(
    source_desc: str,
    skeleton_count: int,
    metric_label: str,
    metric_key: str,
    scale_mode: str,
    diagnostics: dict,
    heatmap_data: dict,
    all_entries: list[dict],
) -> str:
    rows = heatmap_data["rows"]
    cols = heatmap_data["cols"]
    stats = heatmap_data["stats"]

    lines = []
    lines.append("=== Trolljump LoRA Static Scanner ===")
    lines.append(f"Source:      {source_desc}")
    if skeleton_count > 0:
        lines.append(f"Skeleton:    MODEL architecture ({skeleton_count} Linear/Conv layers mapped)")
    lines.append(f"Metric:      {metric_label} | Scale: {scale_mode}")
    lines.append(
        f"Tensors:     {diagnostics['paired_layers']} analyzed layers "
        f"({diagnostics['raw_keys']} raw entries) | "
        f"Unpaired: {len(diagnostics['unpaired_keys'])} | "
        f"Skipped/Other: {diagnostics['skipped_non_tensor'] + len(diagnostics['unrecognized_keys'])}"
    )

    # Ranks & alpha summary
    ranks_c = diagnostics["ranks_counter"]
    if ranks_c:
        rank_parts = [f"r={r} ({cnt})" for r, cnt in sorted(ranks_c.items())]
        alpha_str = ""
        if diagnostics["alpha_info"]:
            alphas = sorted({round(a, 4) for a, _ in diagnostics["alpha_info"]})
            alpha_str = f" | alpha={alphas[:4]}"
        if diagnostics["implicit_alpha_count"] > 0:
            alpha_str += f" | implicit alpha ({diagnostics['implicit_alpha_count']})"
        lines.append(f"Ranks:       {', '.join(rank_parts)}{alpha_str}")

    group_counts = collections.Counter(r["group"] for r in rows)
    grp_summary = ", ".join(f"{g} ({cnt})" for g, cnt in group_counts.items())
    lines.append(f"Grid:        {len(rows)} rows x {len(cols)} cols | Groups: {grp_summary or 'none'}")
    lines.append(f"Submodules:  {', '.join(c['label'] for c in cols) if cols else 'none'}")
    lines.append(f"Scan time:   {stats['scan_time_sec']:.3f} s")

    lines.append("")
    lines.append(f"--- Energy Distribution ({metric_label}) ---")
    lines.append(
        f"Min: {stats['min']:.6f} | Median: {stats['median']:.6f} | "
        f"P95: {stats['p95']:.6f} | Max: {stats['max']:.6f}"
    )
    total_cells = max(1, stats["total_cells"])
    unused_total = stats["missing_cells"] + stats["zero_cells"]
    pct_unused = 100.0 * unused_total / total_cells
    lines.append(
        f"Cells:       Active={stats['active_cells']} | Zeroed={stats['zero_cells']} | "
        f"Missing={stats['missing_cells']} | Total={stats['total_cells']} ({pct_unused:.1f}% white)"
    )

    # Top-10 hottest tensors
    active_entries = [e for e in all_entries if e["status"] == "active"]
    active_entries.sort(key=lambda e: e[metric_key], reverse=True)

    lines.append("")
    lines.append("--- Top-10 Hottest Tensors ---")
    if not active_entries:
        lines.append("  (no active non-zero tensors)")
    else:
        for idx, e in enumerate(active_entries[:10], start=1):
            shape_str = "x".join(str(d) for d in e["shape"]) if e.get("shape") else "?"
            rank_str = f"r={e['rank']}" if e.get("rank") is not None else e.get("patch_type", "diff")
            lines.append(
                f"{idx:2d}. {e['key']:<38} | "
                f"RMS={e['rms']:.6f} | Frob={e['frobenius']:.4f} | "
                f"Spec={e['spectral']:.4f} | {rank_str:<6} | ({shape_str})"
            )

    # Row / Block ASCII Profile
    lines.append("")
    lines.append(f"--- Block Profile (Mean {metric_key.upper()} per Row) ---")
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
                f"{r['mean']:.6f} ({r['active_count']:2d}/{r['total_count']:2d} active){peak_tag}"
            )

    # Diagnostics & Warnings
    lines.append("")
    lines.append("--- Diagnostics & Warnings ---")
    warnings_found = False

    zero_rows = [r["label"] for r in rows if r["active_count"] == 0]
    if zero_rows:
        warnings_found = True
        preview = ", ".join(zero_rows[:12])
        more = f" (+{len(zero_rows) - 12} more)" if len(zero_rows) > 12 else ""
        lines.append(f"- Inactive / pruned rows ({len(zero_rows)}): {preview}{more}")

    if diagnostics["skipped_non_tensor"] > 0:
        warnings_found = True
        lines.append(f"- Skipped {diagnostics['skipped_non_tensor']} non-tensor entries.")

    if diagnostics["unpaired_keys"]:
        warnings_found = True
        sample = ", ".join(diagnostics["unpaired_keys"][:5])
        lines.append(f"- Unpaired LoRA keys ({len(diagnostics['unpaired_keys'])}): {sample}")

    if diagnostics["unrecognized_keys"]:
        warnings_found = True
        sample = ", ".join(diagnostics["unrecognized_keys"][:5])
        lines.append(f"- Unrecognized/unsupported entries ({len(diagnostics['unrecognized_keys'])}): {sample}")

    if not warnings_found:
        lines.append("- Clean scan. No issues detected.")

    return "\n".join(lines)


def _safe_console_print(text: str) -> None:
    """Prints report to server console without crashing on legacy Windows encodings."""
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"), flush=True)


# ---------------------------------------------------------------------------
# ComfyUI Node Class
# ---------------------------------------------------------------------------

_METRIC_MAP = {
    "RMS (Normalized)": "rms",
    "Frobenius (Total Energy)": "frobenius",
    "Spectral (Max Direction)": "spectral",
}


class LoRA_Static_Scanner:
    @classmethod
    def INPUT_TYPES(cls):
        lora_list = ["None"] + folder_paths.get_filename_list("loras")
        return {
            "required": {
                "metric": (
                    list(_METRIC_MAP.keys()),
                    {"default": "Spectral (Max Direction)"},
                ),
                "scale_mode": (
                    ["Logarithmic", "Linear", "Percentile (98%)"],
                    {"default": "Percentile (98%)"},
                ),
                "cell_size": (
                    "INT",
                    {"default": 28, "min": 12, "max": 96, "step": 2},
                ),
                "lora_name": (
                    lora_list,
                    {"default": "None"},
                ),
            },
            "optional": {
                "lora": ("LORA_MODEL",),
                "model": ("MODEL",),
            },
        }

    RETURN_TYPES = ("HEATMAP_DATA", "IMAGE", "STRING")
    RETURN_NAMES = ("heatmap", "image", "log")
    FUNCTION = "scan_lora"
    CATEGORY = "advanced/loaders/Trolljump"

    def scan_lora(
        self,
        metric: str,
        scale_mode: str,
        cell_size: int,
        lora_name: str,
        lora=None,
        model=None,
    ):
        t0 = time.perf_counter()
        metric_key = _METRIC_MAP.get(metric, "rms")

        # Build optional canonical key_map and architecture skeleton from MODEL
        key_map = {}
        skeleton_keys = set()
        if model is not None:
            try:
                key_map = comfy.lora.model_lora_keys_unet(model.model, {})
            except Exception:
                key_map = {}
            skeleton_keys = _extract_model_skeleton(model)

        # Select data source by priority: LORA_MODEL -> lora_name file -> MODEL.patches
        source_desc = "None"
        entries = {}
        diagnostics = {
            "raw_keys": 0,
            "paired_layers": 0,
            "skipped_non_tensor": 0,
            "unrecognized_keys": [],
            "unpaired_keys": [],
            "ranks_counter": collections.Counter(),
            "alpha_info": [],
            "implicit_alpha_count": 0,
        }

        if lora is not None and isinstance(lora, dict) and len(lora) > 0:
            source_desc = "LORA_MODEL (in-memory)"
            entries, diagnostics = _extract_from_state_dict(lora, key_map)
        elif lora_name and lora_name != "None":
            source_desc = f"File: {lora_name}"
            lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
            lora_sd = comfy.utils.load_torch_file(lora_path, safe_load=True)
            entries, diagnostics = _extract_from_state_dict(lora_sd, key_map)
        elif model is not None:
            source_desc = "MODEL.patches (active runtime patches)"
            entries, diagnostics = _extract_from_model_patches(model)
        else:
            source_desc = "Empty (connect lora, model, or select lora_name)"

        # Combine LoRA keys and MODEL skeleton keys into a unified 2D grid
        all_keys = set(entries.keys()) | skeleton_keys

        row_meta = {}  # row_label -> (group, sort_key)
        col_set = set()
        coord_map = {}  # (row_label, col_label) -> entry or missing stub

        for k in all_keys:
            group, row_label, row_sort_key, col_label = _parse_arch_coords(k)
            if row_label not in row_meta:
                row_meta[row_label] = (group, row_sort_key)
            col_set.add(col_label)

            if k in entries:
                # If multiple keys map to the same grid slot, keep the higher-energy entry
                prev = coord_map.get((row_label, col_label))
                if prev is None or prev["status"] == "missing" or entries[k][metric_key] > prev[metric_key]:
                    coord_map[(row_label, col_label)] = entries[k]
            else:
                if (row_label, col_label) not in coord_map:
                    coord_map[(row_label, col_label)] = {
                        "key": k,
                        "status": "missing",
                        "rms": 0.0,
                        "frobenius": 0.0,
                        "spectral": 0.0,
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
                if info is not None and info["status"] == "active":
                    active_coords.append((r_idx, c_idx))
                    active_raw_vals.append(float(info[metric_key]))

        norm_list, scale_low, scale_high = _normalize_values(active_raw_vals, scale_mode)
        norm_lookup = {coord: norm_val for coord, norm_val in zip(active_coords, norm_list)}

        # Assemble 2D cells matrix and per-row statistics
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
                        "rms": 0.0,
                        "frobenius": 0.0,
                        "spectral": 0.0,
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
                    if status == "active":
                        active_cells += 1
                        row_active += 1
                        row_vals.append(val)
                        norm_val = float(norm_lookup.get((r_idx, c_idx), 0.0))
                    elif status == "zero":
                        zero_cells += 1
                        norm_val = 0.0
                    else:
                        missing_cells += 1
                        norm_val = 0.0

                    row_cells.append({
                        "status": status,
                        "value": val,
                        "norm": norm_val,
                        "rms": float(info["rms"]),
                        "frobenius": float(info["frobenius"]),
                        "spectral": float(info["spectral"]),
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

        # Global distribution stats
        if active_raw_vals:
            arr_vals = np.asarray(active_raw_vals, dtype=np.float64)
            v_min = float(arr_vals.min())
            v_med = float(np.median(arr_vals))
            v_p95 = float(np.percentile(arr_vals, 95))
            v_max = float(arr_vals.max())
        else:
            v_min = v_med = v_p95 = v_max = 0.0

        scan_time = time.perf_counter() - t0
        total_cells = len(rows_out) * len(cols_out)

        title = f"Trolljump LoRA Static Scanner | {metric}"
        subtitle = (
            f"{source_desc} | Scale: {scale_mode} | "
            f"Active: {active_cells}/{total_cells} | "
            f"Range: {v_min:.4g} .. {v_max:.4g}"
        )

        heatmap_data = {
            "version": 1,
            "tool": "static_scanner",
            "title": title,
            "subtitle": subtitle,
            "source": source_desc,
            "metric": metric,
            "metric_key": metric_key,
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
                "scan_time_sec": scan_time,
            },
        }

        image_tensor = _render_heatmap_image(heatmap_data, cell_size=cell_size)

        log_text = _build_report_text(
            source_desc=source_desc,
            skeleton_count=len(skeleton_keys),
            metric_label=metric,
            metric_key=metric_key,
            scale_mode=scale_mode,
            diagnostics=diagnostics,
            heatmap_data=heatmap_data,
            all_entries=list(entries.values()),
        )

        # Print exact same report to server console
        _safe_console_print(log_text)

        return (heatmap_data, image_tensor, log_text)
