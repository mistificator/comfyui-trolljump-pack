import collections
import math
import os
import time

import numpy as np
import torch

import comfy.lora
import comfy.utils
import folder_paths

from .lora_static_scanner import (
    _LORA_SUFFIX_RULES,
    _canonicalize_with_keymap,
    _clean_base_key,
    _compute_dense_metrics,
    _compute_lowrank_metrics,
    _extract_model_skeleton,
    _flatten_lora_pair,
    _normalize_values,
    _parse_arch_coords,
    _render_heatmap_image,
    _safe_console_print,
    _unpack_model_patch_item,
)


# ---------------------------------------------------------------------------
# Metric Definitions (Shared with Heatmap Viewer)
# ---------------------------------------------------------------------------

_STACK_METRIC_MAP = {
    "Overlap Count": "overlap_count",
    "Conflict Load (Competing RMS)": "competing_rms",
    "Subspace Overlap (Max |cos| %)": "max_abs_cos",
    "Cancellation (%)": "cancellation_pct",
    "Total Stack RMS": "sum_rms",
    "Net Merged RMS": "net_rms",
}

_STACK_METRIC_OPTIONS = [
    {"key": "overlap_count", "label": "Overlap Count", "unit": ""},
    {"key": "competing_rms", "label": "Conflict Load", "unit": ""},
    {"key": "max_abs_cos", "label": "Max |cos| (%)", "unit": "%"},
    {"key": "cancellation_pct", "label": "Cancel (%)", "unit": "%"},
    {"key": "sum_rms", "label": "Total RMS", "unit": ""},
    {"key": "net_rms", "label": "Net RMS", "unit": ""},
]


# ---------------------------------------------------------------------------
# Exact Low-Rank Inner Product & Layer Factor Extraction
# ---------------------------------------------------------------------------

def _short_lora_label(raw_name: str, fallback_idx: int) -> str:
    """Produces a compact display label for a LoRA file path."""
    if not raw_name:
        return f"LoRA#{fallback_idx}"
    base = os.path.basename(str(raw_name))
    stem, _ = os.path.splitext(base)
    return stem if len(stem) <= 32 else (stem[:29] + "...")


def _extract_factors_from_state_dict(
    lora_sd: dict,
    key_map: dict[str, str],
    model_strength: float,
    clip_strength: float,
    source_id: int,
    source_label: str,
) -> tuple[dict[str, dict], dict]:
    """
    Parses a LoRA state dict into per-layer factor records:
      kind='lowrank': stores scaled B (m, r) and A (r, n) in float32 on CPU
      kind='dense':   stores scaled dense diff tensor in float32 on CPU
    """
    grouped = collections.defaultdict(dict)
    skipped_non_tensor = 0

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
            continue

        canon_k = _canonicalize_with_keymap(base_k, key_map)
        clean_k = _clean_base_key(canon_k)
        grouped[clean_k][matched_role] = val

    factors = {}
    zeroed_count = 0

    for clean_k, parts in grouped.items():
        is_clip = any(tag in clean_k.lower() for tag in ("text_encoder", "cond_stage", "lora_te", "clip_"))
        eff_str = clip_strength if is_clip else model_strength

        if "up" in parts and "down" in parts:
            b_mat, a_mat = _flatten_lora_pair(parts["up"], parts["down"], parts.get("mid"))
            rank = int(b_mat.shape[1])
            alpha_t = parts.get("alpha")
            if alpha_t is not None:
                alpha_val = float(alpha_t.detach().cpu().float().mean().item())
                scale = eff_str * (alpha_val / float(max(1, rank)))
            else:
                alpha_val = float(rank)
                scale = eff_str

            rms, frob, _ = _compute_lowrank_metrics(b_mat, a_mat, scale=scale)
            if frob <= 1e-12:
                zeroed_count += 1
                continue

            m, n = int(b_mat.shape[0]), int(a_mat.shape[1])
            factors[clean_k] = {
                "source_id": source_id,
                "source_label": source_label,
                "kind": "lowrank",
                "b_scaled": (b_mat * scale).contiguous(),
                "a_mat": a_mat.contiguous(),
                "frob": frob,
                "rms": rms,
                "rank": rank,
                "alpha": alpha_val,
                "scale": scale,
                "shape": [m, n],
                "numel": max(1, m * n),
                "patch_type": "locon" if parts.get("mid") is not None else "lora",
            }
        elif "diff" in parts:
            diff_t = parts["diff"]
            rms, frob, _ = _compute_dense_metrics(diff_t, scale=eff_str)
            if frob <= 1e-12:
                zeroed_count += 1
                continue

            dense_f = (diff_t.detach().to(device="cpu", dtype=torch.float32) * eff_str).contiguous()
            shape = [int(d) for d in dense_f.shape]
            factors[clean_k] = {
                "source_id": source_id,
                "source_label": source_label,
                "kind": "dense",
                "dense": dense_f,
                "frob": frob,
                "rms": rms,
                "rank": None,
                "alpha": None,
                "scale": eff_str,
                "shape": shape,
                "numel": max(1, int(dense_f.numel())),
                "patch_type": "diff",
            }

    meta = {
        "skipped_non_tensor": skipped_non_tensor,
        "zeroed_count": zeroed_count,
    }
    return factors, meta


def _extract_sources_from_model_patches(model, start_source_id: int) -> tuple[list[dict], dict[str, list[dict]]]:
    """
    Extracts per-patch factors from MODEL.patches, grouping patches by slot index
    (patch#1, patch#2, ...) so stacked patches on the model can be compared pairwise.
    """
    patches_dict = getattr(model, "patches", {}) or {}
    by_slot = collections.defaultdict(dict)  # slot_idx -> {clean_k: factor}

    for raw_key, patch_list in patches_dict.items():
        key_str = raw_key[0] if isinstance(raw_key, tuple) and len(raw_key) > 0 else str(raw_key)
        clean_k = _clean_base_key(key_str)
        if not patch_list:
            continue

        for slot_idx, item in enumerate(patch_list):
            if not isinstance(item, tuple) or len(item) < 2:
                continue

            strength_patch = float(item[0])
            patch_obj = item[1]
            strength_model = float(item[2]) if len(item) >= 3 and item[2] is not None else 1.0
            eff_strength = strength_patch * strength_model
            if abs(eff_strength) < 1e-12:
                continue

            ptype, pdata = _unpack_model_patch_item(patch_obj)
            source_id = start_source_id + slot_idx
            source_label = f"MODEL.patch#{slot_idx + 1}"

            if ptype == "lora" and isinstance(pdata, tuple) and len(pdata) >= 2:
                up, down = pdata[0], pdata[1]
                alpha = pdata[2] if len(pdata) > 2 else None
                mid = pdata[3] if len(pdata) > 3 else None
                if not (isinstance(up, torch.Tensor) and isinstance(down, torch.Tensor)):
                    continue

                b_mat, a_mat = _flatten_lora_pair(up, down, mid)
                rank = int(b_mat.shape[1])
                if alpha is not None:
                    alpha_val = float(alpha.detach().cpu().float().mean().item()) if isinstance(alpha, torch.Tensor) else float(alpha)
                    scale = eff_strength * (alpha_val / float(max(1, rank)))
                else:
                    alpha_val = float(rank)
                    scale = eff_strength

                rms, frob, _ = _compute_lowrank_metrics(b_mat, a_mat, scale=scale)
                if frob <= 1e-12:
                    continue

                m, n = int(b_mat.shape[0]), int(a_mat.shape[1])
                by_slot[slot_idx][clean_k] = {
                    "source_id": source_id,
                    "source_label": source_label,
                    "kind": "lowrank",
                    "b_scaled": (b_mat * scale).contiguous(),
                    "a_mat": a_mat.contiguous(),
                    "frob": frob,
                    "rms": rms,
                    "rank": rank,
                    "alpha": alpha_val,
                    "scale": scale,
                    "shape": [m, n],
                    "numel": max(1, m * n),
                    "patch_type": "locon" if mid is not None else "lora",
                }
            elif ptype == "diff" and pdata is not None:
                diff_t = pdata[0] if isinstance(pdata, (tuple, list)) else pdata
                if not isinstance(diff_t, torch.Tensor):
                    continue
                rms, frob, _ = _compute_dense_metrics(diff_t, scale=eff_strength)
                if frob <= 1e-12:
                    continue
                dense_f = (diff_t.detach().to(device="cpu", dtype=torch.float32) * eff_strength).contiguous()
                by_slot[slot_idx][clean_k] = {
                    "source_id": source_id,
                    "source_label": source_label,
                    "kind": "dense",
                    "dense": dense_f,
                    "frob": frob,
                    "rms": rms,
                    "rank": None,
                    "alpha": None,
                    "scale": eff_strength,
                    "shape": [int(d) for d in dense_f.shape],
                    "numel": max(1, int(dense_f.numel())),
                    "patch_type": "diff",
                }

    roster = []
    per_key_factors = collections.defaultdict(list)
    for slot_idx in sorted(by_slot.keys()):
        fdict = by_slot[slot_idx]
        source_id = start_source_id + slot_idx
        label = f"MODEL.patch#{slot_idx + 1}"
        mean_rms = float(np.mean([f["rms"] for f in fdict.values()])) if fdict else 0.0
        roster.append({
            "id": source_id,
            "label": label,
            "full_name": label,
            "model_strength": 1.0,
            "clip_strength": 1.0,
            "layer_count": len(fdict),
            "overlap_layers": 0,
            "mean_rms": mean_rms,
            "zeroed_count": 0,
        })
        for ck, fac in fdict.items():
            per_key_factors[ck].append(fac)

    return roster, per_key_factors


def _frobenius_inner_product(f1: dict, f2: dict) -> tuple[float, bool]:
    """
    Computes exact Frobenius inner product <delta_W_1, delta_W_2>_F on CPU
    without forming full m x n matrices for low-rank LoRA pairs.
    Returns (inner_product, shapes_compatible).
    """
    if f1["kind"] == "lowrank" and f2["kind"] == "lowrank":
        b1, a1 = f1["b_scaled"], f1["a_mat"]
        b2, a2 = f2["b_scaled"], f2["a_mat"]
        if b1.shape[0] != b2.shape[0] or a1.shape[1] != a2.shape[1]:
            return 0.0, False
        # tr((B1^T B2) (A2 A1^T)) == sum((B1^T B2) * (A2 A1^T)^T)
        mb = torch.matmul(b1.T, b2)  # (r1, r2)
        ma = torch.matmul(a2, a1.T)  # (r2, r1)
        val = float(torch.sum(mb * ma.T).item())
        return (val if math.isfinite(val) else 0.0), True

    if f1["kind"] == "dense" and f2["kind"] == "dense":
        d1, d2 = f1["dense"], f2["dense"]
        if d1.shape != d2.shape:
            return 0.0, False
        val = float(torch.sum(d1 * d2).item())
        return (val if math.isfinite(val) else 0.0), True

    # Mixed: one lowrank, one dense
    lr, dn = (f1, f2) if f1["kind"] == "lowrank" else (f2, f1)
    b, a = lr["b_scaled"], lr["a_mat"]
    d = dn["dense"]
    if d.numel() != b.shape[0] * a.shape[1]:
        return 0.0, False
    d2d = d.reshape(b.shape[0], a.shape[1])
    # <B A, D>_F = tr(A^T B^T D) = sum((B^T D) * A)
    bt_d = torch.matmul(b.T, d2d)  # (r, n)
    val = float(torch.sum(bt_d * a).item())
    return (val if math.isfinite(val) else 0.0), True


# ---------------------------------------------------------------------------
# Human-Readable Report Builder (Text Pin + Console)
# ---------------------------------------------------------------------------

def _build_stack_report(
    source_desc: str,
    roster: list[dict],
    pair_stats: dict,
    metric_label: str,
    metric_key: str,
    scale_mode: str,
    heatmap_data: dict,
    all_entries: list[dict],
    warnings_list: list[str],
    skeleton_count: int,
) -> str:
    rows = heatmap_data["rows"]
    stats = heatmap_data["stats"]
    is_pct = metric_key in ("max_abs_cos", "cancellation_pct")
    unit = "%" if is_pct else ""

    lines = []
    lines.append("=== Trolljump LoRA Stack Scanner ===")
    lines.append(f"Sources:     {source_desc}")
    if skeleton_count > 0:
        lines.append(f"Skeleton:    MODEL architecture ({skeleton_count} Linear/Conv layers mapped)")
    lines.append(f"Metric:      {metric_label} | Scale: {scale_mode}")
    lines.append(
        f"Summary:     {len(roster)} active LoRA(s) | "
        f"{stats['touched_layers']} patched layers | "
        f"{stats['overlapping_layers']} overlapping layers (2+ LoRAs) | "
        f"Max overlap: {stats['max_overlap']}"
    )
    lines.append(f"Scan time:   {stats['scan_time_sec']:.3f} s")

    # Roster per LoRA
    lines.append("")
    lines.append("--- LoRA Roster (Per-Source Coverage) ---")
    if not roster:
        lines.append("  (no active LoRAs loaded)")
    else:
        for idx, r in enumerate(roster, start=1):
            ov_pct = 100.0 * r["overlap_layers"] / max(1, r["layer_count"])
            lines.append(
                f" #{idx:02d} {r['label']:<32} | str={r['model_strength']:+.2f}/{r['clip_strength']:+.2f} | "
                f"layers={r['layer_count']:3d} | shared={r['overlap_layers']:3d} ({ov_pct:5.1f}%) | "
                f"meanRMS={r['mean_rms']:.5f}"
            )

    # Pairwise LoRA-vs-LoRA matrix
    lines.append("")
    lines.append("--- Pairwise LoRA Overlap & Alignment ---")
    if not pair_stats:
        lines.append("  (need at least 2 overlapping LoRAs for pairwise comparison)")
    else:
        sorted_pairs = sorted(
            pair_stats.values(),
            key=lambda p: (p["shared_layers"], p["mean_abs_cos"]),
            reverse=True,
        )
        for p in sorted_pairs[:20]:
            signed_cos = p["mean_signed_cos"] * 100.0
            abs_cos = p["mean_abs_cos"] * 100.0
            peak_cos = p["peak_signed_cos"] * 100.0
            relation = "OPPOSING" if signed_cos < -10.0 else ("ALIGNED" if signed_cos > 10.0 else "ORTHOGONAL")
            lines.append(
                f" {p['label_a']}  <->  {p['label_b']}"
            )
            lines.append(
                f"     shared={p['shared_layers']:3d} | mean|cos|={abs_cos:5.1f}% | "
                f"signed={signed_cos:+6.1f}% ({relation}) | "
                f"peak={peak_cos:+6.1f}% @ {p['peak_key']}"
            )

    # Global metric distribution
    lines.append("")
    lines.append(f"--- Metric Distribution ({metric_label}) ---")
    lines.append(
        f"Min: {stats['min']:.4f}{unit} | Median: {stats['median']:.4f}{unit} | "
        f"P95: {stats['p95']:.4f}{unit} | Max: {stats['max']:.4f}{unit}"
    )
    total_cells = max(1, stats["total_cells"])
    unused_total = stats["missing_cells"] + stats["zero_cells"]
    pct_unused = 100.0 * unused_total / total_cells
    lines.append(
        f"Cells:       Active={stats['active_cells']} | Zero/Single={stats['zero_cells']} | "
        f"Missing={stats['missing_cells']} | Total={stats['total_cells']} ({pct_unused:.1f}% white)"
    )

    # Top-10 Collisions / Hotspots
    ranked = [e for e in all_entries if e[metric_key] > 0.0]
    ranked.sort(key=lambda e: (e[metric_key], e["competing_rms"], e["overlap_count"]), reverse=True)

    lines.append("")
    lines.append(f"--- Top-10 Hotspots ({metric_label}) ---")
    if not ranked:
        lines.append("  (no hotspots for selected metric)")
    else:
        for idx, e in enumerate(ranked[:10], start=1):
            pair_note = f" | pair={e['top_pair']}" if e.get("top_pair") else ""
            lines.append(
                f"{idx:2d}. {e['key']:<36} | n={e['overlap_count']:2d} | "
                f"CompRMS={e['competing_rms']:.5f} | Max|cos|={e['max_abs_cos']:5.1f}% | "
                f"Cancel={e['cancellation_pct']:4.1f}%{pair_note}"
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
    high_cancel = [e for e in all_entries if e["cancellation_pct"] >= 15.0]
    if high_cancel:
        top_c = sorted(high_cancel, key=lambda x: x["cancellation_pct"], reverse=True)[:5]
        sample = ", ".join(f"{e['key']} ({e['cancellation_pct']:.1f}%)" for e in top_c)
        warnings_list.append(
            f"Detected {len(high_cancel)} layer(s) with strong destructive cancellation (>=15%): {sample}"
        )

    if not warnings_list:
        lines.append("- Clean stack scan. No missing files or destructive conflicts detected.")
    else:
        for w in warnings_list:
            lines.append(f"- {w}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# ComfyUI Node Class
# ---------------------------------------------------------------------------

class LoRA_Stack_Scanner:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "metric": (
                    list(_STACK_METRIC_MAP.keys()),
                    {"default": "Conflict Load (Competing RMS)"},
                ),
                "scale_mode": (
                    ["Logarithmic", "Linear", "Percentile (98%)"],
                    {"default": "Linear"},
                ),
                "model_usage": (
                    ["Auto (Patches if no Stack)", "Skeleton Only", "Include MODEL.patches"],
                    {"default": "Auto (Patches if no Stack)"},
                ),
                "cell_size": (
                    "INT",
                    {"default": 28, "min": 12, "max": 96, "step": 2},
                ),
            },
            "optional": {
                "lora_stack": ("LORA_STACK",),
                "model": ("MODEL",),
                "lora_extra": ("LORA_MODEL",),
            },
        }

    RETURN_TYPES = ("HEATMAP_DATA", "IMAGE", "STRING")
    RETURN_NAMES = ("heatmap", "image", "log")
    FUNCTION = "scan_stack"
    CATEGORY = "advanced/loaders/Trolljump"

    def scan_stack(
        self,
        metric: str,
        scale_mode: str,
        model_usage: str,
        cell_size: int,
        lora_stack=None,
        model=None,
        lora_extra=None,
    ):
        t0 = time.perf_counter()
        metric_key = _STACK_METRIC_MAP.get(metric, "competing_rms")

        # Optional canonical keymap and architecture skeleton from MODEL
        key_map = {}
        skeleton_keys = set()
        if model is not None:
            try:
                key_map = comfy.lora.model_lora_keys_unet(model.model, {})
            except Exception:
                key_map = {}
            skeleton_keys = _extract_model_skeleton(model)

        roster = []
        per_key_factors = collections.defaultdict(list)
        warnings_list = []
        source_tags = []
        next_source_id = 0

        has_stack = lora_stack is not None and len(lora_stack) > 0
        has_extra = lora_extra is not None and isinstance(lora_extra, dict) and len(lora_extra) > 0

        # 1. Load entries from LORA_STACK
        if has_stack:
            source_tags.append(f"LORA_STACK ({len(lora_stack)} items)")
            for idx, item in enumerate(lora_stack, start=1):
                if not isinstance(item, (tuple, list)) or len(item) < 2:
                    warnings_list.append(f"Skipped malformed LORA_STACK entry #{idx}.")
                    continue

                lora_name = item[0]
                model_str = float(item[1])
                clip_str = float(item[2]) if len(item) >= 3 and item[2] is not None else model_str

                if not lora_name or lora_name == "None":
                    continue
                if abs(model_str) < 1e-6 and abs(clip_str) < 1e-6:
                    warnings_list.append(f"Skipped zero-strength LoRA in stack: {lora_name}")
                    continue

                lora_path = folder_paths.get_full_path("loras", lora_name)
                if lora_path is None:
                    warnings_list.append(f"LoRA file not found on disk: {lora_name}")
                    continue

                lora_sd = comfy.utils.load_torch_file(lora_path, safe_load=True)
                label = _short_lora_label(lora_name, idx)
                fac_map, meta = _extract_factors_from_state_dict(
                    lora_sd=lora_sd,
                    key_map=key_map,
                    model_strength=model_str,
                    clip_strength=clip_str,
                    source_id=next_source_id,
                    source_label=label,
                )

                mean_rms = float(np.mean([f["rms"] for f in fac_map.values()])) if fac_map else 0.0
                roster.append({
                    "id": next_source_id,
                    "label": label,
                    "full_name": str(lora_name),
                    "model_strength": model_str,
                    "clip_strength": clip_str,
                    "layer_count": len(fac_map),
                    "overlap_layers": 0,
                    "mean_rms": mean_rms,
                    "zeroed_count": meta["zeroed_count"],
                })
                for ck, fac in fac_map.items():
                    per_key_factors[ck].append(fac)

                next_source_id += 1

        # 2. Optional in-memory LORA_MODEL (e.g., from Equalizer or Mixer)
        if has_extra:
            source_tags.append("LORA_MODEL (extra)")
            fac_map, meta = _extract_factors_from_state_dict(
                lora_sd=lora_extra,
                key_map=key_map,
                model_strength=1.0,
                clip_strength=1.0,
                source_id=next_source_id,
                source_label="LORA_MODEL(in-mem)",
            )
            mean_rms = float(np.mean([f["rms"] for f in fac_map.values()])) if fac_map else 0.0
            roster.append({
                "id": next_source_id,
                "label": "LORA_MODEL(in-mem)",
                "full_name": "LORA_MODEL (in-memory)",
                "model_strength": 1.0,
                "clip_strength": 1.0,
                "layer_count": len(fac_map),
                "overlap_layers": 0,
                "mean_rms": mean_rms,
                "zeroed_count": meta["zeroed_count"],
            })
            for ck, fac in fac_map.items():
                per_key_factors[ck].append(fac)
            next_source_id += 1

        # 3. Optional MODEL.patches depending on model_usage mode
        include_patches = (
            model is not None
            and (
                model_usage == "Include MODEL.patches"
                or (model_usage == "Auto (Patches if no Stack)" and not has_stack and not has_extra)
            )
        )
        if include_patches:
            m_roster, m_factors = _extract_sources_from_model_patches(model, start_source_id=next_source_id)
            if m_roster:
                source_tags.append(f"MODEL.patches ({len(m_roster)} slot(s))")
                roster.extend(m_roster)
                for ck, flist in m_factors.items():
                    per_key_factors[ck].extend(flist)
                next_source_id += len(m_roster)

        source_desc = " + ".join(source_tags) if source_tags else "Empty (connect lora_stack, model, or lora_extra)"
        roster_by_id = {r["id"]: r for r in roster}

        # 4. Compute exact per-layer overlap & pairwise collision statistics
        entries = {}
        pair_accum = {}  # (id_a, id_b) -> stats accumulator
        incompatible_shape_layers = 0

        for clean_k, fac_list in per_key_factors.items():
            k_cnt = len(fac_list)
            frob_list = [f["frob"] for f in fac_list]
            rms_list = [f["rms"] for f in fac_list]
            sum_rms = float(sum(rms_list))
            max_rms = float(max(rms_list)) if rms_list else 0.0
            competing_rms = max(0.0, sum_rms - max_rms) if k_cnt >= 2 else 0.0

            orth_sq = float(sum(fr * fr for fr in frob_list))
            net_sq = orth_sq
            max_abs_cos = 0.0
            min_signed_cos = 0.0
            max_signed_cos = 0.0
            top_pair_str = ""
            top_pair_abs = -1.0

            if k_cnt >= 2:
                for fac in fac_list:
                    r_entry = roster_by_id.get(fac["source_id"])
                    if r_entry is not None:
                        r_entry["overlap_layers"] += 1

                signed_cos_vals = []
                for i in range(k_cnt):
                    for j in range(i + 1, k_cnt):
                        fi, fj = fac_list[i], fac_list[j]
                        ip, ok = _frobenius_inner_product(fi, fj)
                        if not ok:
                            incompatible_shape_layers += 1
                            continue

                        net_sq += 2.0 * ip
                        denom = fi["frob"] * fj["frob"]
                        cos_ij = max(-1.0, min(1.0, ip / denom)) if denom > 1e-18 else 0.0
                        abs_c = abs(cos_ij)
                        signed_cos_vals.append(cos_ij)

                        if abs_c > top_pair_abs:
                            top_pair_abs = abs_c
                            top_pair_str = f"{fi['source_label']}<->{fj['source_label']} ({cos_ij * 100.0:+.1f}%)"

                        # Update global LoRA-vs-LoRA pairwise statistics
                        id_a, id_b = sorted((fi["source_id"], fj["source_id"]))
                        pkey = (id_a, id_b)
                        pa = pair_accum.get(pkey)
                        if pa is None:
                            pa = {
                                "label_a": roster_by_id[id_a]["label"],
                                "label_b": roster_by_id[id_b]["label"],
                                "shared_layers": 0,
                                "sum_abs_cos": 0.0,
                                "sum_signed_cos": 0.0,
                                "peak_abs_cos": -1.0,
                                "peak_signed_cos": 0.0,
                                "peak_key": clean_k,
                            }
                            pair_accum[pkey] = pa

                        pa["shared_layers"] += 1
                        pa["sum_abs_cos"] += abs_c
                        pa["sum_signed_cos"] += cos_ij
                        if abs_c > pa["peak_abs_cos"]:
                            pa["peak_abs_cos"] = abs_c
                            pa["peak_signed_cos"] = cos_ij
                            pa["peak_key"] = clean_k

                if signed_cos_vals:
                    max_abs_cos = max(abs(c) for c in signed_cos_vals) * 100.0
                    min_signed_cos = min(signed_cos_vals) * 100.0
                    max_signed_cos = max(signed_cos_vals) * 100.0

            net_frob = math.sqrt(max(0.0, net_sq))
            orth_frob = math.sqrt(max(0.0, orth_sq))
            ref_numel = max(f["numel"] for f in fac_list)
            net_rms = net_frob / math.sqrt(float(max(1, ref_numel)))

            if k_cnt >= 2 and orth_frob > 1e-12:
                cancellation_pct = max(0.0, (1.0 - (net_frob / orth_frob)) * 100.0)
            else:
                cancellation_pct = 0.0

            ranks = [f["rank"] for f in fac_list if f["rank"] is not None]
            total_rank = int(sum(ranks)) if ranks else None
            lora_labels = [f["source_label"] for f in fac_list]

            entries[clean_k] = {
                "key": clean_k,
                "status": "active",
                "overlap_count": float(k_cnt),
                "competing_rms": competing_rms,
                "max_abs_cos": max_abs_cos,
                "min_signed_cos": min_signed_cos,
                "max_signed_cos": max_signed_cos,
                "cancellation_pct": cancellation_pct,
                "sum_rms": sum_rms,
                "net_rms": net_rms,
                "loras": lora_labels,
                "top_pair": top_pair_str,
                "rank": total_rank,
                "alpha": None,
                "scale": None,
                "shape": fac_list[0]["shape"],
                "patch_type": "stack" if k_cnt > 1 else fac_list[0]["patch_type"],
                "patch_count": k_cnt,
            }

        if incompatible_shape_layers > 0:
            warnings_list.append(
                f"Skipped pairwise cosine on {incompatible_shape_layers} shape-mismatched pair(s) (treated as orthogonal)."
            )

        # Finalize global pair averages
        pair_stats = {}
        for pkey, pa in pair_accum.items():
            cnt = max(1, pa["shared_layers"])
            pair_stats[pkey] = {
                "label_a": pa["label_a"],
                "label_b": pa["label_b"],
                "shared_layers": pa["shared_layers"],
                "mean_abs_cos": pa["sum_abs_cos"] / cnt,
                "mean_signed_cos": pa["sum_signed_cos"] / cnt,
                "peak_signed_cos": pa["peak_signed_cos"],
                "peak_key": pa["peak_key"],
            }

        # 5. Assemble unified 2D grid (patched layers + model skeleton)
        all_keys = set(entries.keys()) | skeleton_keys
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
                        "overlap_count": 0.0,
                        "competing_rms": 0.0,
                        "max_abs_cos": 0.0,
                        "min_signed_cos": 0.0,
                        "max_signed_cos": 0.0,
                        "cancellation_pct": 0.0,
                        "sum_rms": 0.0,
                        "net_rms": 0.0,
                        "loras": [],
                        "top_pair": "",
                        "rank": None,
                        "alpha": None,
                        "scale": None,
                        "shape": None,
                        "patch_type": "none",
                        "patch_count": 0,
                    }

        sorted_row_labels = sorted(row_meta.keys(), key=lambda rl: row_meta[rl][1])
        sorted_col_labels = sorted(col_set)

        # Normalize strictly positive values for selected metric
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
                if info is None or info["status"] == "missing":
                    missing_cells += 1
                    row_cells.append({
                        "status": "missing",
                        "value": 0.0,
                        "norm": 0.0,
                        "overlap_count": 0.0,
                        "competing_rms": 0.0,
                        "max_abs_cos": 0.0,
                        "cancellation_pct": 0.0,
                        "sum_rms": 0.0,
                        "net_rms": 0.0,
                        "loras": [],
                        "top_pair": "",
                        "rank": None,
                        "alpha": None,
                        "scale": None,
                        "shape": None,
                        "key": info["key"] if info is not None else f"{rl}.{cl}",
                        "patch_type": "none",
                        "patch_count": 0,
                    })
                else:
                    val = float(info[metric_key])
                    if val > 0.0:
                        active_cells += 1
                        row_active += 1
                        row_vals.append(val)
                        norm_val = float(norm_lookup.get((r_idx, c_idx), 0.0))
                        cell_status = "active"
                    else:
                        zero_cells += 1
                        norm_val = 0.0
                        cell_status = "zero"

                    row_cells.append({
                        "status": cell_status,
                        "value": val,
                        "norm": norm_val,
                        "overlap_count": float(info["overlap_count"]),
                        "competing_rms": float(info["competing_rms"]),
                        "max_abs_cos": float(info["max_abs_cos"]),
                        "cancellation_pct": float(info["cancellation_pct"]),
                        "sum_rms": float(info["sum_rms"]),
                        "net_rms": float(info["net_rms"]),
                        "loras": info["loras"],
                        "top_pair": info["top_pair"],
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

        overlapping_layers = sum(1 for e in entries.values() if e["overlap_count"] >= 2)
        max_overlap = int(max((e["overlap_count"] for e in entries.values()), default=0))
        total_cells = len(rows_out) * len(cols_out)
        scan_time = time.perf_counter() - t0
        unit = "%" if metric_key in ("max_abs_cos", "cancellation_pct") else ""

        title = f"Trolljump LoRA Stack Scanner | {metric}"
        subtitle = (
            f"{source_desc} | Overlapping: {overlapping_layers}/{len(entries)} | "
            f"Scale: {scale_mode} | Range: {v_min:.3g}{unit} .. {v_max:.3g}{unit}"
        )

        heatmap_data = {
            "version": 1,
            "tool": "stack_scanner",
            "title": title,
            "subtitle": subtitle,
            "source": source_desc,
            "metric": metric,
            "metric_key": metric_key,
            "metric_options": _STACK_METRIC_OPTIONS,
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
                "touched_layers": len(entries),
                "overlapping_layers": overlapping_layers,
                "max_overlap": max_overlap,
                "scan_time_sec": scan_time,
            },
        }

        image_tensor = _render_heatmap_image(heatmap_data, cell_size=cell_size)
        log_text = _build_stack_report(
            source_desc=source_desc,
            roster=roster,
            pair_stats=pair_stats,
            metric_label=metric,
            metric_key=metric_key,
            scale_mode=scale_mode,
            heatmap_data=heatmap_data,
            all_entries=list(entries.values()),
            warnings_list=warnings_list,
            skeleton_count=len(skeleton_keys),
        )

        # Print exact same report to server console
        _safe_console_print(log_text)

        return (heatmap_data, image_tensor, log_text)
