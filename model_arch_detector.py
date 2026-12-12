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
ARCH_FLUX1_DEV = "flux1_dev"
ARCH_FLUX2_KLEIN = "flux2_klein"
ARCH_QWEN_IMAGE = "qwen_image"
ARCH_QWEN_IMAGE_21 = "qwen_image_21"
ARCH_SDXL = "sdxl"
ARCH_SD15 = "sd15"
ARCH_MINIMAX_H3 = "minimax_h3"
ARCH_WAN = "wan"
ARCH_UNKNOWN = "unknown"

MODEL_TYPE_CHOICES: List[str] = [
    "Auto",
    "Z Image",
    "Krea 2",
    "Flux.1 Dev",
    "Flux.2 Klein",
    "Qwen Image / Edit",
    "Qwen Image 2.1",
    "SDXL (Pony / Illustrious)",
    "SD 1.5",
    "MiniMax H3",
    "Wan 2.1 / 2.2",
]

ARCH_DISPLAY_TO_ID: Dict[str, str] = {
    "Auto": ARCH_AUTO,
    "Z Image": ARCH_Z_IMAGE,
    "Krea 2": ARCH_KREA2,
    "Flux.1 Dev": ARCH_FLUX1_DEV,
    "Flux.2 Klein": ARCH_FLUX2_KLEIN,
    "Qwen Image / Edit": ARCH_QWEN_IMAGE,
    "Qwen Image 2.1": ARCH_QWEN_IMAGE_21,
    "SDXL (Pony / Illustrious)": ARCH_SDXL,
    "SD 1.5": ARCH_SD15,
    "MiniMax H3": ARCH_MINIMAX_H3,
    "Wan 2.1 / 2.2": ARCH_WAN,
}

ARCH_ID_TO_DISPLAY: Dict[str, str] = {
    ARCH_AUTO: "Auto",
    ARCH_Z_IMAGE: "Z Image",
    ARCH_KREA2: "Krea 2",
    ARCH_FLUX1_DEV: "Flux.1 Dev",
    ARCH_FLUX2_KLEIN: "Flux.2 Klein",
    ARCH_QWEN_IMAGE: "Qwen Image / Edit",
    ARCH_QWEN_IMAGE_21: "Qwen Image 2.1",
    ARCH_SDXL: "SDXL (Pony / Illustrious)",
    ARCH_SD15: "SD 1.5",
    ARCH_MINIMAX_H3: "MiniMax H3",
    ARCH_WAN: "Wan 2.1 / 2.2",
    ARCH_UNKNOWN: "Unknown",
}

ARCH_FAMILY_MAP: Dict[str, str] = {
    ARCH_Z_IMAGE: "dit",
    ARCH_KREA2: "dit",
    ARCH_FLUX1_DEV: "dit",
    ARCH_FLUX2_KLEIN: "dit",
    ARCH_QWEN_IMAGE: "dit",
    ARCH_QWEN_IMAGE_21: "dit",
    ARCH_SDXL: "unet",
    ARCH_SD15: "unet",
    ARCH_MINIMAX_H3: "audio_video_dit",
    ARCH_WAN: "video_dit",
    ARCH_UNKNOWN: "unknown",
}

BLOCK_LIST_CANDIDATES: Tuple[str, ...] = (
    "blocks",
    "layers",
    "transformer_blocks",
    "double_blocks",
    "single_blocks",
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

    if hasattr(model_or_module, "model") and hasattr(model_or_module.model, "diffusion_model"):
        base_model = model_or_module.model
        dm = base_model.diffusion_model
        cfg = getattr(base_model, "model_config", None)
        cfg_name = type(cfg).__name__ if cfg is not None else ""
        return base_model, dm, cfg_name

    if hasattr(model_or_module, "diffusion_model") and isinstance(model_or_module.diffusion_model, nn.Module):
        dm = model_or_module.diffusion_model
        cfg = getattr(model_or_module, "model_config", None)
        cfg_name = type(cfg).__name__ if cfg is not None else ""
        return model_or_module, dm, cfg_name

    if isinstance(model_or_module, nn.Module):
        return None, model_or_module, ""

    return None, None, ""


def resolve_module_by_path(root: nn.Module, path: str) -> Optional[nn.Module]:
    """Safely resolves a dotted module path like 'cap_embedder.1' or 'txt_in.out_layer'."""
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


def _has_real_vector_in(dm: nn.Module) -> bool:
    vec_in = getattr(dm, "vector_in", None)
    if vec_in is None or isinstance(vec_in, nn.Identity):
        return False
    return len(collect_linear_layers(vec_in)) > 0


def _is_qwen21_txt_in(dm: nn.Module) -> bool:
    txt_in = getattr(dm, "txt_in", None)
    if txt_in is None or is_linear_like(txt_in):
        return False
    sub_names = {n for n, _ in txt_in.named_children()}
    return ("in_layer" in sub_names or "out_layer" in sub_names or "text_norm" in sub_names)


def _discover_text_pathway_names(dm: nn.Module, arch_id: str) -> List[str]:
    """Returns ordered top-level child names forming the text entry pathway of diffusion_model."""
    if arch_id == ARCH_Z_IMAGE:
        return [n for n in ("cap_embedder",) if hasattr(dm, n)]

    if arch_id == ARCH_KREA2:
        names = [c for c in ("txtfusion", "txt_fusion", "txtmlp", "txt_mlp") if hasattr(dm, c)]
        if not names:
            names = [
                n for n, _ in dm.named_children()
                if any(k in n.lower() for k in ("txt", "text", "cap"))
                and not any(bad in n.lower() for bad in ("adaln", "mod", "time", "block", "final"))
            ]
        return names

    if arch_id == ARCH_WAN:
        return [n for n in ("text_embedding",) if hasattr(dm, n)]

    if arch_id in (ARCH_FLUX1_DEV, ARCH_FLUX2_KLEIN):
        return [n for n in ("txt_in",) if hasattr(dm, n)]

    if arch_id == ARCH_QWEN_IMAGE:
        # Qwen Image v1 / Edit passes encoder_hidden_states through txt_norm -> txt_in
        return [n for n in ("txt_norm", "txt_in") if hasattr(dm, n)]

    if arch_id == ARCH_QWEN_IMAGE_21:
        # Qwen Image 2.1 bundles text_norm -> in_layer -> act -> out_layer inside txt_in
        return [n for n in ("txt_in",) if hasattr(dm, n)]

    if arch_id == ARCH_SDXL:
        return [n for n in ("label_emb",) if hasattr(dm, n)]

    if arch_id == ARCH_SD15:
        return []

    if arch_id == ARCH_MINIMAX_H3:
        # Native ComfyUI MiniMax H3: preprocess_text_embeds = token_refiner(condition_proj(x[0])).unsqueeze(0)
        # Target condition_proj (5120 -> 5376, bias=True, BF16) directly.
        if hasattr(dm, "condition_proj"):
            return ["condition_proj"]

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
    Auto-detects the model family among all supported architectures, or honors an explicit
    user override from MODEL_TYPE_CHOICES (or canonical arch_id).
    """
    _, dm, cfg_name = unwrap_model(model_or_module)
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
        or ("condition_proj" in child_names and "token_refiner" in child_names)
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

    # 3. Z Image / Z Image Turbo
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

    # 4. Qwen Image 2.1 (check BEFORE Qwen Image v1 and Flux)
    elif (
        "qwenimage21" in dm_cls_low
        or "qwen_image21" in dm_cls_low
        or "qwenimage21" in cfg_low
        or "qwen_image_21" in cfg_low
        or "qwen_image21" in cfg_low
        or _is_qwen21_txt_in(dm)
        or (("qwen" in dm_cls_low or "qwen" in cfg_low) and "modulation" in child_names and num_blocks <= 40)
    ):
        arch_id = ARCH_QWEN_IMAGE_21
        confidence = 0.99
        reason = "Qwen Image 2.1 compound txt_in (text_norm/in_layer/out_layer) + 32 blocks signature"

    # 5. Qwen Image / Qwen Image Edit (v1, 20B, 60 blocks)
    elif (
        "qwen" in dm_cls_low
        or "qwen" in cfg_low
        or ("txt_norm" in child_names and "txt_in" in child_names and "transformer_blocks" in child_names)
        or ("time_text_embed" in child_names and "txt_in" in child_names and "transformer_blocks" in child_names)
    ):
        arch_id = ARCH_QWEN_IMAGE
        confidence = 0.98
        reason = "Qwen Image / Edit txt_norm + txt_in + transformer_blocks signature"

    # 6. Wan 2.1 / 2.2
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

    # 7. Flux family: split Flux.2 Klein vs Flux.1 Dev
    elif (
        "flux" in dm_cls_low
        or "flux" in cfg_low
        or ("txt_in" in child_names and "double_blocks" in child_names and "single_blocks" in child_names)
    ):
        txt_in = getattr(dm, "txt_in", None)
        txt_has_bias = (txt_in is not None and getattr(txt_in, "bias", None) is not None)
        has_vec_in = _has_real_vector_in(dm)

        if (
            "flux2" in cfg_low
            or "klein" in cfg_low
            or "flux2" in dm_cls_low
            or (not txt_has_bias and not has_vec_in)
        ):
            arch_id = ARCH_FLUX2_KLEIN
            confidence = 0.98
            reason = "Flux.2 Klein signature (ops_bias=False, no vector_in)"
        else:
            arch_id = ARCH_FLUX1_DEV
            confidence = 0.98
            reason = "Flux.1 Dev signature (txt_in + vector_in + double/single_blocks)"

    # 8. SDXL (Pony / Illustrious)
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
        reason = "SDXL UNet signature (input/middle/output_blocks + label_emb)"

    # 9. SD 1.5 (and classic SD UNet without label_emb)
    elif (
        "sd15" in cfg_low
        or "sd1" in cfg_low
        or (
            "input_blocks" in child_names
            and "middle_block" in child_names
            and "output_blocks" in child_names
            and "label_emb" not in child_names
        )
    ):
        arch_id = ARCH_SD15
        confidence = 0.96
        reason = "SD 1.5 UNet signature (input/middle/output_blocks, no label_emb)"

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
# Helper for Future Nodes: Detection from LoRA / Checkpoint State Dict Keys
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
    elif (
        "txt_in.in_layer" in joined
        or "txt_in.out_layer" in joined
        or "txt_in.text_norm" in joined
        or ("transformer_blocks." in joined and "modulation.1." in joined)
    ):
        arch_id, conf, reason = ARCH_QWEN_IMAGE_21, 0.97, "keys contain Qwen Image 2.1 txt_in.in_layer/modulation.1"
    elif ("txt_norm." in joined and "txt_in." in joined) or ("time_text_embed." in joined and "transformer_blocks." in joined):
        arch_id, conf, reason = ARCH_QWEN_IMAGE, 0.95, "keys contain Qwen Image txt_norm/time_text_embed + transformer_blocks"
    elif "text_embedding" in joined or "patch_embedding" in joined:
        arch_id, conf, reason = ARCH_WAN, 0.95, "keys contain text_embedding/patch_embedding"
    elif "double_blocks" in joined or "single_blocks" in joined:
        if "vector_in" in joined or "txt_in.bias" in joined or "guidance_in" in joined:
            arch_id, conf, reason = ARCH_FLUX1_DEV, 0.93, "keys contain Flux.1 double/single_blocks + vector_in/guidance_in"
        else:
            arch_id, conf, reason = ARCH_FLUX2_KLEIN, 0.88, "keys contain Flux double/single_blocks without vector_in"
    elif "input_blocks" in joined or "output_blocks" in joined or "down_blocks" in joined:
        if "label_emb" in joined or "add_embedding" in joined or "transformer_blocks.9" in joined:
            arch_id, conf, reason = ARCH_SDXL, 0.95, "keys contain UNet blocks + SDXL label_emb/add_embedding"
        else:
            arch_id, conf, reason = ARCH_SD15, 0.88, "keys contain UNet blocks without SDXL label_emb"
    else:
        max_blk = -1
        for k in key_list:
            m = re.search(r"(?:blocks|layers|transformer_blocks)[\._](\d+)", k)
            if m:
                max_blk = max(max_blk, int(m.group(1)))
        if max_blk == 27:
            arch_id, conf, reason = ARCH_KREA2, 0.55, "28 blocks heuristic (0..27)"
        elif max_blk == 29:
            arch_id, conf, reason = ARCH_Z_IMAGE, 0.55, "30 layers heuristic (0..29)"
        elif max_blk == 31 and "transformer_blocks" in joined:
            arch_id, conf, reason = ARCH_QWEN_IMAGE_21, 0.65, "32 transformer_blocks heuristic (0..31)"
        elif max_blk == 59 and "transformer_blocks" in joined:
            arch_id, conf, reason = ARCH_QWEN_IMAGE, 0.65, "60 transformer_blocks heuristic (0..59)"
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