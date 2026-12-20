import json
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from .model_arch_detector import (
    ARCH_AUTO,
    ARCH_DISPLAY_TO_ID,
    ARCH_FLUX1_DEV,
    ARCH_FLUX2,
    ARCH_FLUX2_KLEIN,
    ARCH_FLUX3,
    ARCH_ID_TO_DISPLAY,
    ARCH_KREA2,
    ARCH_MINIMAX_H3,
    ARCH_MOSS_IMAGE,
    ARCH_QWEN_IMAGE,
    ARCH_QWEN_IMAGE_21,
    ARCH_SD15,
    ARCH_SDXL,
    ARCH_UNKNOWN,
    ARCH_WAN,
    ARCH_Z_IMAGE,
    MODEL_TYPE_CHOICES,
    ModelArchInfo,
    detect_architecture_from_keys,
    detect_model_architecture,
    unwrap_model,
)

NON_BLOCK_NAME = "non_block"

# Compiled key patterns for fast classification
_RE_LORA_B = re.compile(r"(?:^|[\._])lora_b(?:[\._]|$)", re.IGNORECASE)
_RE_LOKR_W1 = re.compile(r"(?:^|[\._])lokr_w1(?:_a)?(?:[\._]|$)", re.IGNORECASE)

_RE_UNET_INPUT = re.compile(r"(?:^|[\._])input_blocks[\._](\d+)(?:[\._]|$)", re.IGNORECASE)
_RE_UNET_MIDDLE = re.compile(r"(?:^|[\._])middle_block(?:[\._]|$)", re.IGNORECASE)
_RE_UNET_OUTPUT = re.compile(r"(?:^|[\._])output_blocks[\._](\d+)(?:[\._]|$)", re.IGNORECASE)
_RE_UNET_DOWN_RES = re.compile(
    r"(?:^|[\._])down_blocks[\._](\d+)[\._](?:resnets|attentions)[\._](\d+)(?:[\._]|$)",
    re.IGNORECASE,
)
_RE_UNET_DOWN_DS = re.compile(
    r"(?:^|[\._])down_blocks[\._](\d+)[\._]downsamplers(?:[\._]|$)",
    re.IGNORECASE,
)
_RE_UNET_MID_DIFF = re.compile(r"(?:^|[\._])mid_block(?:[\._]|$)", re.IGNORECASE)
_RE_UNET_UP_RES = re.compile(
    r"(?:^|[\._])up_blocks[\._](\d+)[\._](?:resnets|attentions)[\._](\d+)(?:[\._]|$)",
    re.IGNORECASE,
)
_RE_UNET_UP_US = re.compile(
    r"(?:^|[\._])up_blocks[\._](\d+)[\._]upsamplers(?:[\._]|$)",
    re.IGNORECASE,
)

_RE_FLUX_DBL = re.compile(
    r"(?:^|[\._])(?:double_blocks|transformer_blocks)[\._](\d+)(?:[\._]|$)",
    re.IGNORECASE,
)
_RE_FLUX_SGL = re.compile(
    r"(?:^|[\._])(?:single_blocks|single_transformer_blocks)[\._](\d+)(?:[\._]|$)",
    re.IGNORECASE,
)

_RE_FLUX3_IMG_MODE = re.compile(
    r"(?:^|[\._])content_mode_blocks[\._]image[\._](\d+)(?:[\._]|$)",
    re.IGNORECASE,
)
_RE_FLUX3_REF_MODE = re.compile(
    r"(?:^|[\._])content_mode_blocks[\._]image_cond[\._](\d+)(?:[\._]|$)",
    re.IGNORECASE,
)
_RE_FLUX3_TXT_MODE = re.compile(
    r"(?:^|[\._])txt_mode_blocks[\._](\d+)(?:[\._]|$)",
    re.IGNORECASE,
)
_RE_FLUX3_LATE_IMG = re.compile(
    r"(?:^|[\._])late_content_mode_blocks[\._]image[\._](\d+)(?:[\._]|$)",
    re.IGNORECASE,
)
_RE_FLUX3_LATE_REF = re.compile(
    r"(?:^|[\._])late_content_mode_blocks[\._]image_cond[\._](\d+)(?:[\._]|$)",
    re.IGNORECASE,
)
_RE_FLUX3_LATE_TXT = re.compile(
    r"(?:^|[\._])late_txt_mode_blocks[\._](\d+)(?:[\._]|$)",
    re.IGNORECASE,
)

_RE_REFINER_EXCLUDE = re.compile(
    r"(?:^|[\._])(?:noise_refiner|context_refiner|token_refiner|text_embedder)[\._]",
    re.IGNORECASE,
)

_RE_GENERIC_BLOCK = re.compile(
    r"(?:^|[\._])(single_transformer_blocks|transformer_blocks|double_blocks|single_blocks|joint_blocks|layers|blocks|blk)[\._](\d+)(?:[\._]|$)",
    re.IGNORECASE,
)

_RE_TRAILING_SUFFIX = re.compile(
    r"(?:\.(?:lora_up|lora_down|lora_a|lora_b|alpha|diff|diff_b|dora_scale|hada_w1_a|hada_w1_b|hada_w2_a|hada_w2_b|lokr_w1|lokr_w2)(?:\.[^.]*)?|\.(?:weight|bias))$",
    re.IGNORECASE,
)


def key_to_str(key: Any) -> str:
    """Normalizes a LoRA or patcher key into a plain string."""
    if isinstance(key, tuple):
        return key[0] if (len(key) > 0 and isinstance(key[0], str)) else " ".join(str(x) for x in key)
    if isinstance(key, str):
        return key
    return str(key)


def snap_to_half(val: float, margin: float = 0.03) -> float:
    """Snaps the value to the nearest multiple of 0.5 within a specified margin."""
    target = round(val * 2.0) / 2.0
    if abs(val - target) <= margin:
        return target
    return val


def is_scalable_lora_key(key: str) -> bool:
    """
    Returns True for LoRA / LyCORIS / Diff tensor keys whose linear scaling
    scales the effective delta weight W_delta linearly (including sign flips).
    """
    low = key.lower()
    if "lora_up" in low or _RE_LORA_B.search(low):
        return True
    if low.endswith(".diff") or low.endswith(".diff_b"):
        return True
    if "hada_w1_a" in low or _RE_LOKR_W1.search(low):
        return True
    return False


def _make_block_entry(name: str, label: str, group: str, description: str = "") -> Dict[str, str]:
    return {
        "name": name,
        "label": label,
        "group": group,
        "desc": description or f"{group}: {name}",
    }


def _build_sequential_blocks(prefix: str, count: int, group: str, label_prefix: Optional[str] = None) -> List[Dict[str, str]]:
    lp = label_prefix if label_prefix is not None else prefix
    width = 2 if count <= 100 else 3
    return [
        _make_block_entry(
            f"{prefix}.{i}",
            f"{lp}.{i:0{width}d}",
            group,
            f"{group} {i} of {count}",
        )
        for i in range(count)
    ]


def _build_flux_blocks(num_double: int, num_single: int) -> List[Dict[str, str]]:
    blocks: List[Dict[str, str]] = []
    for i in range(num_double):
        blocks.append(
            _make_block_entry(
                f"double_blocks.{i}",
                f"dbl.{i:02d}",
                "Double Stream",
                f"Double Stream (MMDiT) block {i} of {num_double}",
            )
        )
    for i in range(num_single):
        blocks.append(
            _make_block_entry(
                f"single_blocks.{i}",
                f"sgl.{i:02d}",
                "Single Stream",
                f"Single Stream DiT block {i} of {num_single}",
            )
        )
    return blocks


def _build_flux3_blocks(
    n_img_mode: int,
    n_ref_mode: int,
    n_txt_mode: int,
    n_single: int,
    n_late_img: int = 0,
    n_late_ref: int = 0,
    n_late_txt: int = 0,
) -> List[Dict[str, str]]:
    blocks: List[Dict[str, str]] = []
    for i in range(n_img_mode):
        blocks.append(
            _make_block_entry(
                f"content_mode_blocks.image.{i}",
                f"img_m.{i:02d}",
                "Image Mode",
                f"Flux.3 Phase 1 image mode block {i} of {n_img_mode}",
            )
        )
    for i in range(n_ref_mode):
        blocks.append(
            _make_block_entry(
                f"content_mode_blocks.image_cond.{i}",
                f"ref_m.{i:02d}",
                "Ref Mode",
                f"Flux.3 Phase 1 image_cond (reference) mode block {i} of {n_ref_mode}",
            )
        )
    for i in range(n_txt_mode):
        blocks.append(
            _make_block_entry(
                f"txt_mode_blocks.{i}",
                f"txt_m.{i:02d}",
                "Text Mode",
                f"Flux.3 Phase 1 text mode block {i} of {n_txt_mode}",
            )
        )
    for i in range(n_single):
        blocks.append(
            _make_block_entry(
                f"single_blocks.{i}",
                f"sgl.{i:02d}",
                "Single Stream",
                f"Flux.3 Phase 2 joint single-stream block {i} of {n_single}",
            )
        )
    for i in range(n_late_img):
        blocks.append(
            _make_block_entry(
                f"late_content_mode_blocks.image.{i}",
                f"l_img.{i:02d}",
                "Late Image Mode",
                f"Flux.3 Phase 3 late image mode block {i} of {n_late_img}",
            )
        )
    for i in range(n_late_ref):
        blocks.append(
            _make_block_entry(
                f"late_content_mode_blocks.image_cond.{i}",
                f"l_ref.{i:02d}",
                "Late Ref Mode",
                f"Flux.3 Phase 3 late image_cond mode block {i} of {n_late_ref}",
            )
        )
    for i in range(n_late_txt):
        blocks.append(
            _make_block_entry(
                f"late_txt_mode_blocks.{i}",
                f"l_txt.{i:02d}",
                "Late Text Mode",
                f"Flux.3 Phase 3 late text mode block {i} of {n_late_txt}",
            )
        )
    return blocks


def _build_unet_blocks(num_in_out: int, arch_label: str) -> List[Dict[str, str]]:
    blocks: List[Dict[str, str]] = []
    for i in range(num_in_out):
        blocks.append(
            _make_block_entry(
                f"input_blocks.{i}",
                f"IN{i:02d}",
                "UNet Down",
                f"{arch_label} input_blocks.{i} (Encoder / Down)",
            )
        )
    blocks.append(
        _make_block_entry(
            "middle_block",
            "MID",
            "UNet Mid",
            f"{arch_label} middle_block (Bottleneck)",
        )
    )
    for i in range(num_in_out):
        blocks.append(
            _make_block_entry(
                f"output_blocks.{i}",
                f"OUT{i:02d}",
                "UNet Up",
                f"{arch_label} output_blocks.{i} (Decoder / Up)",
            )
        )
    return blocks


def _append_non_block(blocks: List[Dict[str, str]]) -> List[Dict[str, str]]:
    out = list(blocks)
    out.append(
        _make_block_entry(
            NON_BLOCK_NAME,
            "non_block",
            "Other",
            "Non-block tensors (text projections, embeddings, refiners, final layers)",
        )
    )
    return out


def _scan_key_stats(keys: Iterable[str]) -> Dict[str, Any]:
    """Scans LoRA keys to extract block index ranges for refining auto-detection."""
    max_by_prefix: Dict[str, int] = {}
    has_unet = False
    max_in = -1
    max_out = -1
    has_mid = False
    has_diffusers_single = False
    f3_max = {
        "img": -1,
        "ref": -1,
        "txt": -1,
        "late_img": -1,
        "late_ref": -1,
        "late_txt": -1,
    }

    for raw_k in keys:
        k = key_to_str(raw_k)
        low = k.lower()

        if "single_transformer_blocks" in low:
            has_diffusers_single = True

        # Flux.3 phase 1 / phase 3 mode blocks
        m = _RE_FLUX3_IMG_MODE.search(k)
        if m:
            f3_max["img"] = max(f3_max["img"], int(m.group(1)))
            continue
        m = _RE_FLUX3_REF_MODE.search(k)
        if m:
            f3_max["ref"] = max(f3_max["ref"], int(m.group(1)))
            continue
        m = _RE_FLUX3_TXT_MODE.search(k)
        if m:
            f3_max["txt"] = max(f3_max["txt"], int(m.group(1)))
            continue
        m = _RE_FLUX3_LATE_IMG.search(k)
        if m:
            f3_max["late_img"] = max(f3_max["late_img"], int(m.group(1)))
            continue
        m = _RE_FLUX3_LATE_REF.search(k)
        if m:
            f3_max["late_ref"] = max(f3_max["late_ref"], int(m.group(1)))
            continue
        m = _RE_FLUX3_LATE_TXT.search(k)
        if m:
            f3_max["late_txt"] = max(f3_max["late_txt"], int(m.group(1)))
            continue

        # UNet blocks
        m = _RE_UNET_INPUT.search(k)
        if m:
            has_unet = True
            max_in = max(max_in, int(m.group(1)))
            continue
        if _RE_UNET_MIDDLE.search(k) or _RE_UNET_MID_DIFF.search(k):
            has_unet = True
            has_mid = True
            continue
        m = _RE_UNET_OUTPUT.search(k)
        if m:
            has_unet = True
            max_out = max(max_out, int(m.group(1)))
            continue
        m = _RE_UNET_DOWN_RES.search(k)
        if m:
            has_unet = True
            max_in = max(max_in, 3 * int(m.group(1)) + int(m.group(2)) + 1)
            continue
        m = _RE_UNET_DOWN_DS.search(k)
        if m:
            has_unet = True
            max_in = max(max_in, 3 * int(m.group(1)) + 3)
            continue
        m = _RE_UNET_UP_RES.search(k)
        if m:
            has_unet = True
            max_out = max(max_out, 3 * int(m.group(1)) + int(m.group(2)))
            continue
        m = _RE_UNET_UP_US.search(k)
        if m:
            has_unet = True
            max_out = max(max_out, 3 * int(m.group(1)) + 2)
            continue

        if _RE_REFINER_EXCLUDE.search(k):
            continue

        m = _RE_GENERIC_BLOCK.search(k)
        if m:
            pfx = m.group(1).lower()
            idx = int(m.group(2))
            max_by_prefix[pfx] = max(max_by_prefix.get(pfx, -1), idx)

    return {
        "max_by_prefix": max_by_prefix,
        "has_unet": has_unet,
        "max_in": max_in,
        "max_out": max_out,
        "has_mid": has_mid,
        "has_diffusers_single": has_diffusers_single,
        "f3_max": f3_max,
    }


def resolve_architecture_and_blocks(
    keys: Iterable[str],
    model_type: str = "Auto",
    model: Any = None,
) -> Tuple[ModelArchInfo, List[Dict[str, str]]]:
    """
    Resolves architecture info via model_arch_detector (live MODEL if available,
    otherwise LoRA keys) and returns (ModelArchInfo, ordered_block_specs).
    """
    key_list = [key_to_str(k) for k in keys]
    stats = _scan_key_stats(key_list)
    max_by = stats["max_by_prefix"]
    f3_max = stats["f3_max"]

    override_norm = (model_type or "Auto").strip()
    override_id = ARCH_DISPLAY_TO_ID.get(override_norm, override_norm.lower())

    dm: Optional[nn.Module] = None
    if model is not None:
        _, dm, _ = unwrap_model(model)
        arch_info = detect_model_architecture(model, override=override_norm)
    elif override_id != ARCH_AUTO and override_id in ARCH_ID_TO_DISPLAY:
        arch_info = ModelArchInfo(
            arch_id=override_id,
            display_name=ARCH_ID_TO_DISPLAY[override_id],
            family="unet" if override_id in (ARCH_SDXL, ARCH_SD15) else "dit",
            confidence=1.0,
            reason=f"manual selection ('{override_norm}')",
            is_manual_override=True,
            is_video=(override_id in (ARCH_WAN, ARCH_MINIMAX_H3)),
        )
    else:
        arch_info = detect_architecture_from_keys(key_list)
        if arch_info.arch_id == ARCH_UNKNOWN:
            if max_by.get("blocks", -1) == 39:
                arch_info = ModelArchInfo(
                    arch_id=ARCH_WAN,
                    display_name=ARCH_ID_TO_DISPLAY[ARCH_WAN],
                    family="video_dit",
                    confidence=0.65,
                    reason="40 blocks heuristic (Wan 14B)",
                    is_video=True,
                )

    arch_id = arch_info.arch_id
    blocks: List[Dict[str, str]] = []

    if arch_id == ARCH_Z_IMAGE:
        n = arch_info.num_blocks if (dm is not None and arch_info.num_blocks > 0) else 30
        n = max(n, max_by.get("layers", -1) + 1)
        blocks = _build_sequential_blocks("layers", n, "Z Image Block", "layers")

    elif arch_id == ARCH_KREA2:
        n = arch_info.num_blocks if (dm is not None and arch_info.num_blocks > 0) else 28
        n = max(n, max_by.get("blocks", -1) + 1)
        blocks = _build_sequential_blocks("blocks", n, "Krea 2 DiT Block", "blocks")

    elif arch_id == ARCH_MOSS_IMAGE:
        n = arch_info.num_blocks if (dm is not None and arch_info.num_blocks > 0) else 42
        n = max(n, max_by.get("layers", -1) + 1)
        blocks = _build_sequential_blocks("layers", n, "MOSS-Image Block", "layers")

    elif arch_id == ARCH_FLUX1_DEV:
        n_dbl = len(getattr(dm, "double_blocks", [])) if dm is not None else 0
        n_sgl = len(getattr(dm, "single_blocks", [])) if dm is not None else 0
        if n_dbl <= 0:
            n_dbl = max(19, max_by.get("double_blocks", -1) + 1, max_by.get("transformer_blocks", -1) + 1)
        if n_sgl <= 0:
            n_sgl = max(38, max_by.get("single_blocks", -1) + 1, max_by.get("single_transformer_blocks", -1) + 1)
        blocks = _build_flux_blocks(n_dbl, n_sgl)

    elif arch_id == ARCH_FLUX2:
        n_dbl = len(getattr(dm, "double_blocks", [])) if dm is not None else 0
        n_sgl = len(getattr(dm, "single_blocks", [])) if dm is not None else 0
        if n_dbl <= 0:
            n_dbl = max(8, max_by.get("double_blocks", -1) + 1, max_by.get("transformer_blocks", -1) + 1)
        if n_sgl <= 0:
            n_sgl = max(48, max_by.get("single_blocks", -1) + 1, max_by.get("single_transformer_blocks", -1) + 1)
        blocks = _build_flux_blocks(n_dbl, n_sgl)

    elif arch_id == ARCH_FLUX2_KLEIN:
        n_dbl = len(getattr(dm, "double_blocks", [])) if dm is not None else 0
        n_sgl = len(getattr(dm, "single_blocks", [])) if dm is not None else 0
        if n_dbl <= 0 or n_sgl <= 0:
            k_dbl = max(max_by.get("double_blocks", -1), max_by.get("transformer_blocks", -1))
            k_sgl = max(max_by.get("single_blocks", -1), max_by.get("single_transformer_blocks", -1))
            if k_dbl >= 0 or k_sgl >= 0:
                if k_dbl <= 4 and k_sgl <= 19:
                    n_dbl, n_sgl = 5, 20  # Klein 4B
                elif k_dbl <= 7 and k_sgl <= 23:
                    n_dbl, n_sgl = 8, 24  # Klein 9B
                else:
                    n_dbl = max(8, k_dbl + 1)
                    n_sgl = max(24, k_sgl + 1)
            else:
                n_dbl, n_sgl = 8, 24
        blocks = _build_flux_blocks(n_dbl, n_sgl)

    elif arch_id == ARCH_FLUX3:
        extra = arch_info.extra or {}
        n_img = int(extra.get("num_content_mode_blocks_image", 0))
        n_ref = int(extra.get("num_content_mode_blocks_image_cond", 0))
        n_txt = int(extra.get("num_txt_mode_blocks", 0))
        n_sgl = int(extra.get("num_single_blocks", 0))
        n_l_img = int(extra.get("num_late_content_mode_blocks_image", 0))
        n_l_ref = int(extra.get("num_late_content_mode_blocks_image_cond", 0))
        n_l_txt = int(extra.get("num_late_txt_mode_blocks", 0))

        if n_img <= 0:
            n_img = max(5, f3_max["img"] + 1)
        if n_ref <= 0:
            n_ref = max(5, f3_max["ref"] + 1) if (f3_max["ref"] >= 0 or dm is None) else 0
        if n_txt <= 0:
            n_txt = max(5, f3_max["txt"] + 1)
        if n_sgl <= 0:
            n_sgl = max(28, max_by.get("single_blocks", -1) + 1)
        n_l_img = max(n_l_img, f3_max["late_img"] + 1)
        n_l_ref = max(n_l_ref, f3_max["late_ref"] + 1)
        n_l_txt = max(n_l_txt, f3_max["late_txt"] + 1)

        blocks = _build_flux3_blocks(n_img, n_ref, n_txt, n_sgl, n_l_img, n_l_ref, n_l_txt)

    elif arch_id == ARCH_QWEN_IMAGE:
        n = arch_info.num_blocks if (dm is not None and arch_info.num_blocks > 0) else 60
        n = max(n, max_by.get("transformer_blocks", -1) + 1)
        blocks = _build_sequential_blocks("transformer_blocks", n, "Qwen Transformer Block", "tb")

    elif arch_id == ARCH_QWEN_IMAGE_21:
        n = arch_info.num_blocks if (dm is not None and arch_info.num_blocks > 0) else 32
        n = max(n, max_by.get("transformer_blocks", -1) + 1, max_by.get("blocks", -1) + 1)
        blocks = _build_sequential_blocks("transformer_blocks", n, "Qwen 2.1 Block", "tb")

    elif arch_id == ARCH_SDXL:
        n_io = len(getattr(dm, "input_blocks", [])) if dm is not None else 0
        if n_io <= 0:
            n_io = max(9, stats["max_in"] + 1, stats["max_out"] + 1)
        blocks = _build_unet_blocks(n_io, "SDXL")

    elif arch_id == ARCH_SD15:
        n_io = len(getattr(dm, "input_blocks", [])) if dm is not None else 0
        if n_io <= 0:
            n_io = max(12, stats["max_in"] + 1, stats["max_out"] + 1)
        blocks = _build_unet_blocks(n_io, "SD 1.5")

    elif arch_id == ARCH_MINIMAX_H3:
        n = arch_info.num_blocks if (dm is not None and arch_info.num_blocks > 0) else 50
        n = max(n, max_by.get("blocks", -1) + 1)
        blocks = _build_sequential_blocks("blocks", n, "MiniMax H3 Block", "blocks")

    elif arch_id == ARCH_WAN:
        n = arch_info.num_blocks if (dm is not None and arch_info.num_blocks > 0) else 0
        if n <= 0:
            k_max = max_by.get("blocks", -1)
            if 0 <= k_max <= 29:
                n = 30  # Wan 1.3B
            else:
                n = max(40, k_max + 1)  # Wan 14B
        blocks = _build_sequential_blocks("blocks", n, "Wan Video DiT Block", "blocks")

    else:
        # Generic fallback: build block list directly from discovered keys or live model
        if dm is not None and arch_info.block_list_name and arch_info.num_blocks > 0:
            blocks = _build_sequential_blocks(
                arch_info.block_list_name,
                arch_info.num_blocks,
                "Model Block",
                arch_info.block_list_name,
            )
        elif stats["has_unet"]:
            n_io = max(9, stats["max_in"] + 1, stats["max_out"] + 1)
            blocks = _build_unet_blocks(n_io, "UNet")
        elif "double_blocks" in max_by or "single_blocks" in max_by:
            blocks = _build_flux_blocks(
                max(0, max_by.get("double_blocks", -1) + 1),
                max(0, max_by.get("single_blocks", -1) + 1),
            )
        elif max_by:
            primary_pfx, primary_max = max(max_by.items(), key=lambda kv: kv[1])
            blocks = _build_sequential_blocks(primary_pfx, primary_max + 1, "Block", primary_pfx)
        else:
            blocks = []

    return arch_info, _append_non_block(blocks)


def classify_key_to_block(
    key: Any,
    arch_id: str,
    valid_block_names: set,
) -> str:
    """
    Maps a LoRA tensor key to its canonical block name from valid_block_names,
    or returns NON_BLOCK_NAME if it does not belong to any main block.
    """
    k = key_to_str(key)

    # 1. UNet architectures (must check BEFORE generic transformer_blocks)
    if arch_id in (ARCH_SDXL, ARCH_SD15) or ("input_blocks.0" in valid_block_names):
        m = _RE_UNET_INPUT.search(k)
        if m:
            cand = f"input_blocks.{int(m.group(1))}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        if _RE_UNET_MIDDLE.search(k) or _RE_UNET_MID_DIFF.search(k):
            return "middle_block" if "middle_block" in valid_block_names else NON_BLOCK_NAME
        m = _RE_UNET_OUTPUT.search(k)
        if m:
            cand = f"output_blocks.{int(m.group(1))}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        m = _RE_UNET_DOWN_RES.search(k)
        if m:
            cand = f"input_blocks.{3 * int(m.group(1)) + int(m.group(2)) + 1}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        m = _RE_UNET_DOWN_DS.search(k)
        if m:
            cand = f"input_blocks.{3 * int(m.group(1)) + 3}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        m = _RE_UNET_UP_RES.search(k)
        if m:
            cand = f"output_blocks.{3 * int(m.group(1)) + int(m.group(2))}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        m = _RE_UNET_UP_US.search(k)
        if m:
            cand = f"output_blocks.{3 * int(m.group(1)) + 2}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        return NON_BLOCK_NAME

    # 2. Flux.3 / Flux.3 Klein 3-phase architecture
    if arch_id == ARCH_FLUX3 or ("content_mode_blocks.image.0" in valid_block_names):
        m = _RE_FLUX3_IMG_MODE.search(k)
        if m:
            cand = f"content_mode_blocks.image.{int(m.group(1))}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        m = _RE_FLUX3_REF_MODE.search(k)
        if m:
            cand = f"content_mode_blocks.image_cond.{int(m.group(1))}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        m = _RE_FLUX3_TXT_MODE.search(k)
        if m:
            cand = f"txt_mode_blocks.{int(m.group(1))}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        m = _RE_FLUX3_LATE_IMG.search(k)
        if m:
            cand = f"late_content_mode_blocks.image.{int(m.group(1))}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        m = _RE_FLUX3_LATE_REF.search(k)
        if m:
            cand = f"late_content_mode_blocks.image_cond.{int(m.group(1))}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        m = _RE_FLUX3_LATE_TXT.search(k)
        if m:
            cand = f"late_txt_mode_blocks.{int(m.group(1))}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        m = _RE_FLUX_SGL.search(k)
        if m:
            cand = f"single_blocks.{int(m.group(1))}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        return NON_BLOCK_NAME

    # 3. Flux.1 / Flux.2 dual-stream + single-stream architectures
    if arch_id in (ARCH_FLUX1_DEV, ARCH_FLUX2, ARCH_FLUX2_KLEIN) or (
        "double_blocks.0" in valid_block_names and "single_blocks.0" in valid_block_names
    ):
        m = _RE_FLUX_SGL.search(k)
        if m:
            cand = f"single_blocks.{int(m.group(1))}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        m = _RE_FLUX_DBL.search(k)
        if m:
            cand = f"double_blocks.{int(m.group(1))}"
            return cand if cand in valid_block_names else NON_BLOCK_NAME
        return NON_BLOCK_NAME

    # 4. Single-list DiT / Transformer architectures (Z Image, Krea 2, MOSS-Image, Qwen, Wan, MiniMax H3)
    if _RE_REFINER_EXCLUDE.search(k):
        return NON_BLOCK_NAME

    m = _RE_GENERIC_BLOCK.search(k)
    if m:
        pfx = m.group(1).lower()
        idx = int(m.group(2))
        direct = f"{pfx}.{idx}"
        if direct in valid_block_names:
            return direct
        # Normalize alternative naming (e.g. blocks.N <-> layers.N <-> transformer_blocks.N)
        for candidate_pfx in ("layers", "blocks", "transformer_blocks", "joint_blocks", "blk"):
            cand = f"{candidate_pfx}.{idx}"
            if cand in valid_block_names:
                return cand

    return NON_BLOCK_NAME


def extract_sublayer_name(key: str, block_name: str) -> str:
    """Extracts a compact human-readable sublayer name for tooltip display."""
    clean = _RE_TRAILING_SUFFIX.sub("", key)
    if block_name != NON_BLOCK_NAME:
        parts = block_name.split(".")
        if len(parts) >= 2:
            pat_str = r"^.*?" + r"[\._]".join(re.escape(p) for p in parts) + r"[\._]"
            shortened = re.sub(pat_str, "", clean, flags=re.IGNORECASE)
            if shortened != clean and shortened:
                return shortened
        elif block_name == "middle_block":
            pat = re.compile(r"^.*?(?:middle_block|mid_block)[\._]", re.IGNORECASE)
            shortened = pat.sub("", clean)
            if shortened != clean and shortened:
                return shortened
    # Fallback: strip common leading prefixes
    for pfx in ("diffusion_model.", "model.diffusion_model.", "transformer.", "lora_unet_", "unet."):
        if clean.startswith(pfx):
            clean = clean[len(pfx):]
            break
    return clean or key


def parse_block_weights_json(
    raw_json: str,
    blocks: List[Dict[str, str]],
    default_val: float,
    min_val: float,
    max_val: float,
) -> Dict[str, float]:
    """
    Parses the serialized block_weights JSON into a {block_name: snapped_float} map.
    Supports {"weights": {name: val}}, flat {name: val}, or positional [val, ...].
    """
    result = {b["name"]: default_val for b in blocks}
    if not raw_json or not isinstance(raw_json, str):
        return result

    try:
        parsed = json.loads(raw_json)
    except Exception:
        return result

    if isinstance(parsed, dict) and isinstance(parsed.get("weights"), dict):
        src = parsed["weights"]
    elif isinstance(parsed, dict):
        src = parsed
    elif isinstance(parsed, list):
        for i, val in enumerate(parsed):
            if i < len(blocks):
                try:
                    fval = snap_to_half(float(val))
                    result[blocks[i]["name"]] = max(min_val, min(max_val, fval))
                except (TypeError, ValueError):
                    pass
        return result
    else:
        return result

    for b in blocks:
        name = b["name"]
        if name in src:
            try:
                fval = snap_to_half(float(src[name]))
                result[name] = max(min_val, min(max_val, fval))
            except (TypeError, ValueError):
                pass
    return result


class LoRA_Equalizer:
    """Universal architecture-aware LoRA block equalizer."""

    PRESETS = ["Custom", "All On", "All Off", "All Inversed"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lora": ("LORA_MODEL",),
                "model_type": (MODEL_TYPE_CHOICES, {"default": "Auto"}),
                "preset": (cls.PRESETS, {"default": "All On"}),
                "block_weights": ("STRING", {"default": "{}", "multiline": False}),
            },
            "optional": {
                "model": ("MODEL",),
            },
        }

    RETURN_TYPES = ("LORA_MODEL",)
    RETURN_NAMES = ("lora",)
    FUNCTION = "apply_equalizer"
    CATEGORY = "advanced/loaders/Trolljump"

    def apply_equalizer(self, lora, model_type, preset, block_weights="{}", model=None):
        lora = lora or {}
        if not lora:
            return {"ui": {"meta": []}, "result": ({},)}

        arch_info, blocks = resolve_architecture_and_blocks(
            lora.keys(),
            model_type=model_type,
            model=model,
        )
        valid_names = {b["name"] for b in blocks}

        # Determine effective per-block weights
        if preset == "All On":
            weights_map = {b["name"]: 1.0 for b in blocks}
        elif preset == "All Off":
            weights_map = {b["name"]: 0.0 for b in blocks}
        elif preset == "All Inversed":
            weights_map = {b["name"]: -1.0 for b in blocks}
        else:  # "Custom"
            weights_map = parse_block_weights_json(
                block_weights,
                blocks,
                default_val=1.0,
                min_val=-2.0,
                max_val=2.0,
            )

        # Build scaled state dict & collect tooltip telemetry per block
        scaled_lora_data: Dict[Any, Any] = {}
        block_tensor_counts: Dict[str, int] = {b["name"]: 0 for b in blocks}
        block_sublayers: Dict[str, List[str]] = {b["name"]: [] for b in blocks}
        block_sublayer_sets: Dict[str, set] = {b["name"]: set() for b in blocks}

        for k, v in lora.items():
            k_str = key_to_str(k)
            blk_name = classify_key_to_block(k_str, arch_info.arch_id, valid_names)
            block_tensor_counts[blk_name] = block_tensor_counts.get(blk_name, 0) + 1

            sub = extract_sublayer_name(k_str, blk_name)
            if sub not in block_sublayer_sets[blk_name]:
                block_sublayer_sets[blk_name].add(sub)
                if len(block_sublayers[blk_name]) < 8:
                    block_sublayers[blk_name].append(sub)

            w = weights_map.get(blk_name, 1.0)

            # Prune zero-weight blocks
            if abs(w) < 1e-6:
                continue

            if isinstance(v, torch.Tensor):
                if v.is_floating_point() and is_scalable_lora_key(k_str):
                    scaled_lora_data[k] = v * w
                else:
                    scaled_lora_data[k] = v.clone()
            else:
                scaled_lora_data[k] = v

        # Pack UI telemetry for dynamic slider layout & tooltips
        ui_blocks = []
        for b in blocks:
            bname = b["name"]
            ui_blocks.append(
                {
                    "name": bname,
                    "label": b["label"],
                    "group": b["group"],
                    "desc": b["desc"],
                    "count": block_tensor_counts.get(bname, 0),
                    "total_targets": len(block_sublayer_sets.get(bname, ())),
                    "targets": block_sublayers.get(bname, []),
                }
            )

        meta = {
            "arch_id": arch_info.arch_id,
            "display_name": arch_info.display_name,
            "confidence": round(float(arch_info.confidence), 2),
            "reason": arch_info.reason,
            "is_manual": bool(arch_info.is_manual_override),
            "preset": preset,
            "weights": weights_map,
            "blocks": ui_blocks,
        }

        return {"ui": {"meta": [meta]}, "result": (scaled_lora_data,)}