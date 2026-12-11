import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


# =============================================================================
# Canonical Architecture Constants & ComfyUI Widget Choices
# =============================================================================

ARCH_AUTO = "auto"
ARCH_Z_IMAGE = "z_image"
ARCH_KREA2 = "krea2"
ARCH_FLUX2_KLEIN = "flux2_klein"
ARCH_SDXL = "sdxl"
ARCH_MINIMAX_H3 = "minimax_h3"
ARCH_WAN = "wan"
ARCH_UNKNOWN = "unknown"

MODEL_TYPE_CHOICES: List[str] = [
    "Auto",
    "Z Image",
    "Krea 2",
    "Flux.2 Klein",
    "SDXL (Pony / Illustrious)",
    "MiniMax H3",
    "Wan 2.1 / 2.2",
]

ARCH_DISPLAY_TO_ID: Dict[str, str] = {
    "Auto": ARCH_AUTO,
    "Z Image": ARCH_Z_IMAGE,
    "Krea 2": ARCH_KREA2,
    "Flux.2 Klein": ARCH_FLUX2_KLEIN,
    "SDXL (Pony / Illustrious)": ARCH_SDXL,
    "MiniMax H3": ARCH_MINIMAX_H3,
    "Wan 2.1 / 2.2": ARCH_WAN,
}

ARCH_ID_TO_DISPLAY: Dict[str, str] = {
    ARCH_AUTO: "Auto",
    ARCH_Z_IMAGE: "Z Image",
    ARCH_KREA2: "Krea 2",
    ARCH_FLUX2_KLEIN: "Flux.2 Klein",
    ARCH_SDXL: "SDXL (Pony / Illustrious)",
    ARCH_MINIMAX_H3: "MiniMax H3",
    ARCH_WAN: "Wan 2.1 / 2.2",
    ARCH_UNKNOWN: "Unknown",
}

ARCH_FAMILY_MAP: Dict[str, str] = {
    ARCH_Z_IMAGE: "dit",
    ARCH_KREA2: "dit",
    ARCH_FLUX2_KLEIN: "dit",
    ARCH_SDXL: "unet",
    ARCH_MINIMAX_H3: "audio_video_dit",
    ARCH_WAN: "video_dit",
    ARCH_UNKNOWN: "unknown",
}

# Candidate transformer block list names across supported DiT models
BLOCK_LIST_CANDIDATES: Tuple[str, ...] = (
    "blocks",
    "layers",
    "double_blocks",
    "single_blocks",
    "transformer_blocks",
    "joint_blocks",
)


@dataclass
class ModelArchInfo:
    """Structured architecture descriptor shared across Trolljump nodes."""
    arch_id: str
    display_name: str
    family: str
    confidence: float
    reason: str
    diffusion_model_class: str = ""
    model_config_class: str = ""
    block_list_name: Optional[str] = None
    num_blocks: int = 0
    is_manual_override: bool = False
    is_video: bool = False
    has_adaln_table: bool = False
    text_pathway_names: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        mode = "manual" if self.is_manual_override else f"auto ({self.confidence:.0%})"
        blk = f"{self.block_list_name}[{self.num_blocks}]" if self.block_list_name else "unet/none"
        return (
            f"{self.display_name} [{self.arch_id}] ({mode}) | "
            f"dm={self.diffusion_model_class} | cfg={self.model_config_class or 'n/a'} | "
            f"blocks={blk} | reason={self.reason}"
        )


# =============================================================================
# Unwrapping & Module Inspection Helpers
# =============================================================================

def unwrap_model(model_or_module: Any) -> Tuple[Optional[Any], Optional[nn.Module], str]:
    """
    Unwraps a ComfyUI ModelPatcher, BaseModel, or raw nn.Module into:
    (base_model, diffusion_model, model_config_class_name).
    """
    if model_or_module is None:
        return None, None, ""

    # ComfyUI ModelPatcher -> BaseModel -> diffusion_model
    if hasattr(model_or_module, "model") and hasattr(model_or_module.model, "diffusion_model"):
        base_model = model_or_module.model
        dm = base_model.diffusion_model
        cfg = getattr(base_model, "model_config", None)
        cfg_name = type(cfg).__name__ if cfg is not None else ""
        return base_model, dm, cfg_name

    # ComfyUI BaseModel -> diffusion_model
    if hasattr(model_or_module, "diffusion_model") and isinstance(model_or_module.diffusion_model, nn.Module):
        dm = model_or_module.diffusion_model
        cfg = getattr(model_or_module, "model_config", None)
        cfg_name = type(cfg).__name__ if cfg is not None else ""
        return model_or_module, dm, cfg_name

    # Raw nn.Module
    if isinstance(model_or_module, nn.Module):
        return None, model_or_module, ""

    return None, None, ""


def resolve_module_by_path(root: nn.Module, path: str) -> Optional[nn.Module]:
    """Safely resolves a dotted module path like 'cap_embedder.1' or 'label_emb.0.0'."""
    if not path:
        return root
    cur: Any = root
    for part in path.split("."):
        if hasattr(cur, part):
            cur = getattr(cur, part)
        elif isinstance(cur, (nn.ModuleList, nn.Sequential)) and part.isdigit():
            idx = int(part)
            if 0 <= idx < len(cur):
                cur = cur[idx]
            else:
                return None
        else:
            return None
    return cur if isinstance(cur, nn.Module) else None


def is_linear_like(mod: nn.Module) -> bool:
    """Detects standard nn.Linear and custom quantized Linear modules (FP8, NVFP4, MXFP8, GGUF, bnb)."""
    if isinstance(mod, nn.Linear):
        return True
    cls_low = type(mod).__name__.lower()
    if any(
        bad in cls_low
        for bad in ("norm", "embed", "conv", "act", "gelu", "silu", "relu", "dropout", "rope", "rotary")
    ):
        return False
    if "linear" in cls_low:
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


def collect_linear_layers(root: nn.Module, prefix: str = "") -> List[Tuple[str, nn.Module]]:
    """Collects (dotted_path, module) pairs for all linear-like leaves inside root."""
    out: List[Tuple[str, nn.Module]] = []

    def _walk(parent: nn.Module, cur_prefix: str):
        if is_linear_like(parent):
            out.append((cur_prefix, parent))
            return
        for name, child in parent.named_children():
            child_path = f"{cur_prefix}.{name}" if cur_prefix else name
            if is_linear_like(child):
                out.append((child_path, child))
            else:
                _walk(child, child_path)

    _walk(root, prefix)
    return out


def find_primary_block_list(dm: nn.Module) -> Tuple[Optional[str], int]:
    """Finds the primary transformer block ModuleList and its length."""
    for name in BLOCK_LIST_CANDIDATES:
        sub = getattr(dm, name, None)
        if isinstance(sub, nn.ModuleList) and len(sub) > 0:
            return name, len(sub)

    best_name: Optional[str] = None
    best_len = 0
    for name, child in dm.named_children():
        if isinstance(child, nn.ModuleList) and len(child) > best_len:
            best_name = name
            best_len = len(child)
    return best_name, best_len


def _has_attr_matching(dm: nn.Module, patterns: Sequence[str]) -> List[str]:
    matched: List[str] = []
    for name, _ in dm.named_children():
        low = name.lower()
        if any(p in low for p in patterns):
            matched.append(name)
    return matched


def _detect_adaln_table(dm: nn.Module) -> bool:
    for name, _ in dm.named_modules():
        low = name.lower()
        if "adaln_t_table" in low or "adalnproj" in low:
            return True
    for name, _ in dm.named_parameters():
        if "adaln_t_table" in name.lower():
            return True
    for name, _ in dm.named_buffers():
        if "adaln_t_table" in name.lower():
            return True
    return False


def _discover_text_pathway_names(dm: nn.Module, arch_id: str) -> List[str]:
    """Returns ordered top-level child names forming the text entry pathway of diffusion_model."""
    if arch_id == ARCH_Z_IMAGE:
        return [n for n in ("cap_embedder",) if hasattr(dm, n)]

    if arch_id == ARCH_KREA2:
        names = []
        for cand in ("txtfusion", "txt_fusion", "txtmlp", "txt_mlp"):
            if hasattr(dm, cand):
                names.append(cand)
        if not names:
            names = [
                n for n, _ in dm.named_children()
                if any(k in n.lower() for k in ("txt", "text", "cap"))
                and not any(bad in n.lower() for bad in ("adaln", "mod", "time", "block", "final"))
            ]
        return names

    if arch_id == ARCH_WAN:
        return [n for n in ("text_embedding",) if hasattr(dm, n)]

    if arch_id == ARCH_FLUX2_KLEIN:
        return [n for n in ("txt_in",) if hasattr(dm, n)]

    if arch_id == ARCH_SDXL:
        return [n for n in ("label_emb",) if hasattr(dm, n)]

    if arch_id == ARCH_MINIMAX_H3:
        preferred = (
            "cap_embedder",
            "text_embedder",
            "text_embedding",
            "text_proj",
            "txt_in",
            "txt_proj",
            "context_embedder",
            "condition_embedder",
            "txt_embedder",
            "token_refiner",
        )
        found = [n for n in preferred if hasattr(dm, n)]
        if found:
            return found
        # Fallback fuzzy scan strictly excluding AdaLN / modulation / audio / video patch layers
        for n, _ in dm.named_children():
            low = n.lower()
            if any(k in low for k in ("txt", "text", "cap", "context", "cond", "token_refiner")):
                if not any(bad in low for bad in ("adaln", "mod", "time", "audio", "img", "video", "patch", "final", "head")):
                    found.append(n)
        return found

    return []


# =============================================================================
# Main Detection Entry Point (Live Model)
# =============================================================================

def detect_model_architecture(model_or_module: Any, override: str = "Auto") -> ModelArchInfo:
    """
    Auto-detects the model family among supported architectures, or honors an explicit
    user override from MODEL_TYPE_CHOICES (or canonical arch_id).
    """
    base_model, dm, cfg_name = unwrap_model(model_or_module)
    if dm is None:
        raise ValueError("detect_model_architecture expected a ComfyUI MODEL, BaseModel, or nn.Module.")

    dm_cls = type(dm).__name__
    dm_cls_low = dm_cls.lower()
    cfg_low = cfg_name.lower()
    child_names = {n for n, _ in dm.named_children()}
    block_list_name, num_blocks = find_primary_block_list(dm)
    has_adaln_table = _detect_adaln_table(dm)

    # Normalize manual override if requested
    override_norm = (override or "Auto").strip()
    override_id = ARCH_DISPLAY_TO_ID.get(override_norm, override_norm.lower())
    if override_id != ARCH_AUTO and override_id in ARCH_ID_TO_DISPLAY:
        return ModelArchInfo(
            arch_id=override_id,
            display_name=ARCH_ID_TO_DISPLAY[override_id],
            family=ARCH_FAMILY_MAP.get(override_id, "unknown"),
            confidence=1.0,
            reason=f"manual selection ('{override_norm}')",
            diffusion_model_class=dm_cls,
            model_config_class=cfg_name,
            block_list_name=block_list_name,
            num_blocks=num_blocks,
            is_manual_override=True,
            is_video=(override_id in (ARCH_WAN, ARCH_MINIMAX_H3)),
            has_adaln_table=has_adaln_table,
            text_pathway_names=_discover_text_pathway_names(dm, override_id),
        )

    # -------------------------------------------------------------------------
    # Ordered Heuristic Matching (most distinctive signatures first)
    # -------------------------------------------------------------------------
    arch_id = ARCH_UNKNOWN
    confidence = 0.0
    reason = "no known signature matched"

    # 1. MiniMax H3
    if (
        "minimax" in dm_cls_low
        or "minimax" in cfg_low
        or "h3" in cfg_low
        or has_adaln_table
        or ("token_refiner" in child_names and num_blocks >= 44)
    ):
        arch_id = ARCH_MINIMAX_H3
        confidence = 0.98 if ("minimax" in dm_cls_low or "minimax" in cfg_low or has_adaln_table) else 0.85
        reason = "MiniMax H3 class/config or adaln_t_table/token_refiner signature"

    # 2. Krea 2
    elif (
        "krea" in dm_cls_low
        or "krea" in cfg_low
        or "txtfusion" in child_names
        or "txtmlp" in child_names
        or "txt_fusion" in child_names
        or "txt_mlp" in child_names
    ):
        arch_id = ARCH_KREA2
        confidence = 0.99
        reason = "Krea 2 txtfusion/txtmlp or class signature"

    # 3. Z Image / Z Image Turbo (Lumina2 / NextDiT)
    elif (
        "zimage" in cfg_low
        or "z_image" in cfg_low
        or "zimage" in dm_cls_low
        or (
            "cap_embedder" in child_names
            and ("context_refiner" in child_names or "noise_refiner" in child_names)
        )
    ):
        arch_id = ARCH_Z_IMAGE
        confidence = 0.98
        reason = "Z Image cap_embedder + context_refiner/noise_refiner signature"

    # 4. Wan 2.1 / 2.2
    elif (
        "wan" in dm_cls_low
        or "wan" in cfg_low
        or (
            "text_embedding" in child_names
            and ("patch_embedding" in child_names or "time_projection" in child_names)
        )
    ):
        arch_id = ARCH_WAN
        confidence = 0.99
        reason = "WanModel text_embedding + patch_embedding/time_projection signature"

    # 5. Flux.2 Klein (and Flux family)
    elif (
        "flux" in dm_cls_low
        or "flux" in cfg_low
        or ("txt_in" in child_names and "double_blocks" in child_names and "single_blocks" in child_names)
    ):
        arch_id = ARCH_FLUX2_KLEIN
        txt_in = getattr(dm, "txt_in", None)
        no_bias = (txt_in is not None and getattr(txt_in, "bias", None) is None)
        no_vec_in = ("vector_in" not in child_names or getattr(dm, "vector_in", None) is None)
        confidence = 0.98 if ("klein" in cfg_low or "flux2" in cfg_low or (no_bias and no_vec_in)) else 0.85
        reason = (
            "Flux.2 Klein signature (txt_in bias=None, double_blocks + single_blocks)"
            if no_bias
            else "Flux architecture (txt_in + double_blocks + single_blocks)"
        )

    # 6. SDXL (Pony / Illustrious)
    elif (
        "sdxl" in cfg_low
        or (
            "input_blocks" in child_names
            and "middle_block" in child_names
            and "output_blocks" in child_names
            and "label_emb" in child_names
        )
    ):
        arch_id = ARCH_SDXL
        confidence = 0.99
        reason = "SDXL UNet signature (input_blocks + middle_block + output_blocks + label_emb)"

    # Extra fallback for generic SD UNet without label_emb
    elif (
        "input_blocks" in child_names
        and "middle_block" in child_names
        and "output_blocks" in child_names
    ):
        arch_id = ARCH_SDXL
        confidence = 0.65
        reason = "UNet fallback (input/middle/output_blocks, no label_emb)"

    return ModelArchInfo(
        arch_id=arch_id,
        display_name=ARCH_ID_TO_DISPLAY.get(arch_id, "Unknown"),
        family=ARCH_FAMILY_MAP.get(arch_id, "unknown"),
        confidence=confidence,
        reason=reason,
        diffusion_model_class=dm_cls,
        model_config_class=cfg_name,
        block_list_name=block_list_name,
        num_blocks=num_blocks,
        is_manual_override=False,
        is_video=(arch_id in (ARCH_WAN, ARCH_MINIMAX_H3)),
        has_adaln_table=has_adaln_table,
        text_pathway_names=_discover_text_pathway_names(dm, arch_id),
    )


# =============================================================================
# Bonus Helper for Future Nodes: Detection from LoRA / Checkpoint State Dict Keys
# =============================================================================

def detect_architecture_from_keys(keys: Iterable[str]) -> ModelArchInfo:
    """
    Infers model architecture purely from state_dict or LoRA key names.
    Useful for LoRA scanners, equalizers, and mixers that do not take a MODEL input.
    """
    key_list = [str(k) for k in keys]
    joined = "\n".join(key_list).lower()

    if "adaln_t_table" in joined or "minimax" in joined:
        arch_id, conf, reason = ARCH_MINIMAX_H3, 0.95, "keys contain adaln_t_table/minimax"
    elif "txtfusion" in joined or "txtmlp" in joined:
        arch_id, conf, reason = ARCH_KREA2, 0.98, "keys contain txtfusion/txtmlp"
    elif "cap_embedder" in joined or "context_refiner" in joined or "noise_refiner" in joined:
        arch_id, conf, reason = ARCH_Z_IMAGE, 0.97, "keys contain cap_embedder/context_refiner"
    elif "text_embedding" in joined or "patch_embedding" in joined:
        arch_id, conf, reason = ARCH_WAN, 0.95, "keys contain text_embedding/patch_embedding"
    elif "double_blocks" in joined or "single_blocks" in joined or "txt_in" in joined:
        arch_id, conf, reason = ARCH_FLUX2_KLEIN, 0.90, "keys contain double_blocks/single_blocks/txt_in"
    elif "input_blocks" in joined or "output_blocks" in joined or "label_emb" in joined or "down_blocks" in joined:
        arch_id, conf, reason = ARCH_SDXL, 0.90, "keys contain UNet input/output/down_blocks or label_emb"
    else:
        # Check max layer index as weak fallback
        max_blk = -1
        for k in key_list:
            m = re.search(r"(?:blocks|layers)[\._](\d+)", k)
            if m:
                max_blk = max(max_blk, int(m.group(1)))
        if max_blk == 27:
            arch_id, conf, reason = ARCH_KREA2, 0.55, "28 blocks heuristic (0..27)"
        elif max_blk == 29:
            arch_id, conf, reason = ARCH_Z_IMAGE, 0.55, "30 layers heuristic (0..29)"
        elif max_blk == 49:
            arch_id, conf, reason = ARCH_MINIMAX_H3, 0.55, "50 blocks heuristic (0..49)"
        else:
            arch_id, conf, reason = ARCH_UNKNOWN, 0.0, "no architecture keys matched"

    return ModelArchInfo(
        arch_id=arch_id,
        display_name=ARCH_ID_TO_DISPLAY.get(arch_id, "Unknown"),
        family=ARCH_FAMILY_MAP.get(arch_id, "unknown"),
        confidence=conf,
        reason=reason,
        is_video=(arch_id in (ARCH_WAN, ARCH_MINIMAX_H3)),
    )