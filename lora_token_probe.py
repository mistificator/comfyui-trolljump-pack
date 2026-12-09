import os
import re
import sys
import json
import time
import math
import struct
import hashlib
import collections

import torch
import torch.nn as nn
import torch.nn.functional as F
import folder_paths
import comfy.utils
import comfy.model_management

try:
    from safetensors.torch import save_file as st_save_file, load_file as st_load_file
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False


CACHE_VERSION = "v4"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")

SCORING_METHODS = {
    "consensus_spectral (balanced, anti-outlier)": "consensus_spectral",
    "whitened_zca (anti-hub LLM)": "whitened_zca",
    "spectral_svd (top singular directions)": "spectral_svd",
    "raw_gain (baseline)": "raw_gain",
}

NOISE_GUARD_MODES = {
    "auto (domain-only on high noise)": "auto",
    "strict (domain-only unless direct text layers)": "strict",
    "off (always synthesize full prompt)": "off",
}


# ---------------------------------------------------------------------------
# Curated Visual Concept Banks (Zero Code/Prose Glue Noise)
# ---------------------------------------------------------------------------

CORE_CONCEPTS = {
    "subject": [
        "woman", "young woman", "man", "girl", "boy", "elderly person", "couple",
        "crowd", "silhouette", "cat", "dog", "wolf", "fox", "horse", "bird",
        "dragon", "monster", "robot", "mecha", "cyborg", "angel", "demon",
        "knight", "samurai", "witch", "astronaut", "car", "sports car",
        "motorcycle", "spaceship", "architecture", "castle", "house",
        "skyscrapers", "flower", "tree", "food", "sword", "guitar", "jewelry",
        "still life", "product shot",
    ],
    "framing_pose": [
        "portrait", "headshot", "close-up face", "extreme close-up",
        "upper body", "cowboy shot", "full body", "from behind",
        "profile view", "looking at viewer", "looking away", "selfie",
        "mirror selfie", "sitting", "standing", "walking", "running",
        "reclining", "action pose", "candid pose",
    ],
    "appearance": [
        "long hair", "short hair", "bob haircut", "blonde hair", "dark hair",
        "black hair", "brown hair", "red hair", "silver hair", "pink hair",
        "curly hair", "wavy hair", "straight hair", "braids", "ponytail",
        "freckles", "blue eyes", "green eyes", "brown eyes", "glowing eyes",
        "glasses", "sunglasses", "beard", "mustache", "tattoo", "scar",
        "natural makeup", "red lipstick", "pale skin", "tanned skin",
        "dark skin", "muscular", "athletic", "curvy", "slim", "smiling",
        "serious expression", "wings", "horns", "elf ears",
    ],
    "clothing": [
        "casual outfit", "evening dress", "summer dress", "gothic dress",
        "wedding dress", "business suit", "leather jacket", "denim jacket",
        "trench coat", "hoodie", "t-shirt", "sweater", "jeans", "skirt",
        "school uniform", "kimono", "medieval armor", "tactical gear",
        "futuristic bodysuit", "cloak", "wizard robe", "swimsuit", "bikini",
        "lingerie", "athletic wear", "hat", "helmet", "crown", "boots",
        "necklace", "earrings",
    ],
    "style": [
        "photorealistic", "candid photograph", "editorial fashion photography",
        "street photography", "film photography", "analog 35mm photo",
        "polaroid photo", "documentary photo", "anime", "manga",
        "cel shading", "chibi", "digital illustration", "concept art",
        "fantasy art", "dark fantasy", "sci-fi art", "oil painting",
        "watercolor painting", "gouache painting", "acrylic painting",
        "charcoal sketch", "pencil drawing", "ink lineart", "comic book",
        "3d render", "octane render", "unreal engine", "claymation",
        "pixel art", "voxel art", "low poly 3d", "flat vector illustration",
        "poster art", "pop art", "art nouveau", "baroque", "impressionism",
        "surrealism", "cyberpunk", "steampunk", "gothic art", "vintage retro",
    ],
    "setting": [
        "city street", "alleyway", "neon cyberpunk city", "cafe", "restaurant",
        "bedroom", "living room", "modern interior", "library", "office",
        "studio backdrop", "white background", "black background",
        "gray studio backdrop", "forest", "foggy woods", "mountains", "beach",
        "ocean", "desert", "snowy landscape", "flower garden", "park",
        "rainy street", "sunset sky", "night sky", "castle interior",
        "cathedral", "ancient ruins", "abandoned building", "outer space",
        "underwater", "rooftop",
    ],
    "lighting_camera": [
        "cinematic lighting", "studio lighting", "natural window light",
        "golden hour", "blue hour", "overcast soft light", "dramatic shadows",
        "chiaroscuro", "rim lighting", "backlit", "volumetric light",
        "neon glow", "candlelight", "harsh direct flash", "bokeh",
        "shallow depth of field", "wide angle", "macro photography",
        "fisheye lens", "dutch angle", "top-down view", "low angle shot",
        "85mm portrait lens", "50mm lens", "film grain", "motion blur",
        "lens flare",
    ],
    "mood_color": [
        "vibrant colors", "pastel palette", "muted earthy tones",
        "warm color palette", "cool blue tones", "neon color palette",
        "monochrome black and white", "sepia tone", "high contrast",
        "low key dark moody", "bright airy", "ethereal dreamy",
        "cozy peaceful", "epic dramatic", "gritty raw", "horror creepy",
        "minimalist clean", "ornate intricate", "glossy reflective",
        "matte texture", "weathered worn", "heavy brushstrokes",
        "halftone dots", "glitch effect", "cinematic color grading",
        "razor sharp detail",
    ],
}

# Extended visual/caption vocabulary used in 'deep' mode (all visual, zero code keywords)
EXTENDED_VISUAL_CONCEPTS = {
    "subject": [
        "ballerina", "bride", "model", "singer", "musician", "soldier",
        "detective", "pirate", "cowboy", "ninja", "elf", "vampire", "fairy",
        "mermaid", "goddess", "queen", "king", "wizard", "clown", "statue",
        "sculpture", "doll", "mannequin", "skeleton", "skull", "ghost",
        "alien", "dinosaur", "lion", "tiger", "bear", "deer", "owl", "eagle",
        "butterfly", "snake", "whale", "shark", "koi fish", "bonsai tree",
        "mushroom", "rose", "cherry blossom", "vintage car", "train",
        "sailboat", "airplane", "tank", "bicycle", "watch", "perfume bottle",
        "coffee cup", "cake", "ramen", "cocktail", "book", "lantern",
        "crystal", "gemstone", "logo design", "typography", "tarot card",
    ],
    "appearance": [
        "messy hair", "wet hair", "bangs", "updo hairstyle", "bun hairstyle",
        "bald", "white hair", "blue hair", "green hair", "purple hair",
        "grey eyes", "hazel eyes", "red eyes", "closed eyes", "wink",
        "smoky eyeshadow", "eyeliner", "blush", "piercing", "nose ring",
        "porcelain skin", "wet skin", "sweat", "rosy cheeks", "dimples",
        "laughing", "pouting", "crying", "angry expression", "surprised",
        "seductive gaze", "stoic", "asian woman", "european woman",
        "black woman", "latina woman", "middle eastern woman",
        "east asian", "nordic", "redhead", "brunette", "blonde",
    ],
    "clothing": [
        "silk dress", "velvet dress", "cocktail dress", "mini skirt",
        "pleated skirt", "crop top", "blouse", "corset", "blazer", "vest",
        "cardigan", "oversized jacket", "bomber jacket", "fur coat",
        "raincoat", "jumpsuit", "overalls", "shorts", "leggings",
        "stockings", "fishnets", "high heels", "sneakers", "gloves",
        "scarf", "choker", "tiara", "veil", "beret", "baseball cap",
        "cowboy hat", "witch hat", "mask", "cape", "streetwear",
        "techwear", "cyberpunk outfit", "victorian dress", "hanfu", "sari",
        "military uniform", "nurse uniform", "maid outfit", "lab coat",
        "spacesuit", "barefoot", "topless", "nude",
    ],
    "style": [
        "studio portrait", "glamour photography", "boudoir photography",
        "paparazzi photo", "disposable camera", "kodak portra",
        "cinestill 800t", "medium format film", "daguerreotype",
        "infrared photography", "long exposure", "double exposure",
        "tilt-shift", "isometric art", "ukiyo-e", "sumi-e ink wash",
        "stained glass", "mosaic", "embroidery", "origami", "papercraft",
        "woodcut print", "linocut", "etching", "pastel chalk",
        "colored pencil", "ballpoint pen", "marker drawing", "graffiti",
        "street mural", "synthwave", "vaporwave", "solarpunk", "dieselpunk",
        "brutalism", "art deco", "rococo", "renaissance painting",
        "pre-raphaelite", "cybernetic", "biomimetic", "retro anime 90s",
        "ghibli style", "pixar 3d style", "blender cycles", "zbrush sculpt",
        "figurine", "miniature diorama", "blueprint schematic",
    ],
    "setting": [
        "hotel room", "bathroom", "kitchen", "balcony", "staircase",
        "elevator", "subway station", "train interior", "car interior",
        "bar", "nightclub", "concert stage", "theater", "museum",
        "art gallery", "greenhouse", "conservatory", "swimming pool",
        "gym", "classroom", "hospital", "laboratory", "workshop", "garage",
        "market street", "japanese alley", "paris street", "new york street",
        "venice canal", "bridge", "harbor", "lighthouse", "cliff", "waterfall",
        "lake", "river", "meadow", "wheat field", "bamboo forest", "jungle",
        "volcano", "cave", "glacier", "canyon", "space station", "alien planet",
        "futuristic corridor", "cyberpunk lab", "throne room", "dungeon",
        "graveyard", "battlefield", "clouds",
    ],
    "lighting_camera": [
        "softbox lighting", "butterfly lighting", "rembrandt lighting",
        "split lighting", "silhouette lighting", "neon rim light",
        "sunbeams", "god rays", "dappled sunlight", "window blinds shadows",
        "moonlight", "firelight", "bioluminescence", "fluorescent light",
        "underwater caustics", "fog", "mist", "haze", "smoke", "raindrops",
        "snowflakes", "sparks", "petals", "confetti", "reflections",
        "puddle reflection", "mirror reflection", "vignette",
        "chromatic aberration", "halation", "bloom", "depth of field",
        "panoramic", "telephoto 135mm", "24mm wide lens", "drone aerial view",
        "over the shoulder", "point of view", "symmetrical composition",
    ],
    "mood_color": [
        "teal and orange", "cyberpunk magenta cyan", "monochromatic red",
        "monochromatic blue", "golden warm glow", "emerald green",
        "crimson red", "obsidian black", "ivory white", "iridescent",
        "holographic", "metallic chrome", "brushed gold", "rusty metal",
        "cracked stone", "wet pavement", "velvet fabric", "silk fabric",
        "lace texture", "denim texture", "leather texture", "wood grain",
        "translucent glass", "frosted glass", "crystalline", "liquid water",
        "flames fire", "electric lightning", "melancholic", "romantic",
        "nostalgic", "serene", "mysterious", "ominous", "whimsical",
        "luxurious", "minimalist", "chaotic", "hyperdetailed", "soft glow",
    ],
}

# Mutually exclusive concept groups so synthesized prompts never contradict themselves
CONFLICT_GROUPS = {
    "hair_color": {
        "blonde hair", "dark hair", "black hair", "brown hair", "red hair",
        "silver hair", "white hair", "pink hair", "blue hair", "green hair",
        "purple hair", "redhead", "brunette", "blonde",
    },
    "hair_length": {
        "long hair", "short hair", "bob haircut", "bald",
    },
    "hair_texture": {
        "curly hair", "wavy hair", "straight hair",
    },
    "eye_color": {
        "blue eyes", "green eyes", "brown eyes", "grey eyes", "hazel eyes",
        "red eyes", "glowing eyes",
    },
    "skin_tone": {
        "pale skin", "tanned skin", "dark skin", "porcelain skin",
    },
    "shot_scale": {
        "extreme close-up", "close-up face", "headshot", "portrait",
        "upper body", "cowboy shot", "full body", "wide angle",
        "macro photography", "panoramic", "drone aerial view",
    },
    "color_scheme": {
        "monochrome black and white", "sepia tone", "vibrant colors",
        "pastel palette", "muted earthy tones", "neon color palette",
        "teal and orange",
    },
    "plain_bg": {
        "white background", "black background", "gray studio backdrop",
    },
    "lighting_key": {
        "low key dark moody", "bright airy", "harsh direct flash",
        "soft diffused light", "overcast soft light",
    },
}

STOP_WORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "all", "your", "can", "said",
    "there", "use", "each", "which", "she", "how", "their", "will", "other",
    "about", "out", "many", "then", "them", "these", "some", "her", "would",
    "make", "like", "him", "into", "time", "look", "two", "more", "write",
    "see", "number", "way", "could", "people", "than", "first", "been", "call",
    "who", "its", "now", "find", "long", "down", "day", "did", "get", "come",
    "made", "may", "part", "over", "new", "also", "back", "after", "only",
    "just", "where", "most", "very", "through", "much", "before", "well",
    "too", "any", "same", "such", "here", "why", "off", "again", "still",
}

ROLE_WEIGHTS = {
    "token_embed": 4.0,
    "text_encoder_early": 3.0,
    "cross_attn_text": 3.0,
    "dit_text_input": 3.0,
    "dit_text_secondary": 1.2,
    "dit_block0": 2.0,
    "text_encoder_deep": 1.0,
    "dit_joint_early": 0.9,
    "diffusion_deep": 0.35,
}

# Leaf layer names that receive rotated attention/MLP outputs rather than the text residual stream
_NON_RESIDUAL_LEAVES = {
    "wo", "o_proj", "out_proj", "c_proj", "proj_out", "to_out",
    "down", "down_proj", "fc2", "w2", "linear2",
}


def _safe_console_print(text):
    """Print to stdout without crashing on Windows cp1251/cp1252 consoles."""
    try:
        print(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        safe = text.encode(enc, errors="replace").decode(enc, errors="replace")
        print(safe)


# ---------------------------------------------------------------------------
# Metadata & LoRA Layer Parsing
# ---------------------------------------------------------------------------

def _read_safetensors_metadata(filepath):
    """Read only the JSON header of a .safetensors file without loading tensors."""
    if not filepath or not os.path.isfile(filepath) or not filepath.lower().endswith(".safetensors"):
        return {}
    try:
        with open(filepath, "rb") as f:
            header_len_bytes = f.read(8)
            if len(header_len_bytes) < 8:
                return {}
            header_len = struct.unpack("<Q", header_len_bytes)[0]
            if header_len <= 0 or header_len > 64 * 1024 * 1024:
                return {}
            header_json = f.read(header_len).decode("utf-8", errors="replace")
            header = json.loads(header_json)
            meta = header.get("__metadata__", {})
            return meta if isinstance(meta, dict) else {}
    except Exception:
        return {}


def _extract_metadata_summary(meta):
    """Extract trigger phrases, training tags, and model hints from safetensors metadata."""
    info = {
        "has_meta": bool(meta),
        "title": "",
        "base_model": "",
        "trigger_phrases": [],
        "top_tags": [],
        "network_info": "",
    }
    if not meta:
        return info

    info["title"] = str(meta.get("modelspec.title") or meta.get("ss_output_name") or "").strip()
    info["base_model"] = str(
        meta.get("ss_base_model_version")
        or meta.get("modelspec.architecture")
        or meta.get("ss_sd_model_name")
        or ""
    ).strip()

    dim = meta.get("ss_network_dim", "")
    alpha = meta.get("ss_network_alpha", "")
    if dim or alpha:
        info["network_info"] = f"dim={dim}, alpha={alpha}"

    for key in ("modelspec.trigger_phrase", "trigger_word", "trigger_words", "activation text", "ss_trigger_word"):
        val = meta.get(key)
        if val:
            parts = [p.strip() for p in str(val).split(",") if p.strip()]
            for p in parts:
                if p not in info["trigger_phrases"]:
                    info["trigger_phrases"].append(p)

    tag_freq_raw = meta.get("ss_tag_frequency")
    if tag_freq_raw:
        try:
            tag_freq_obj = json.loads(tag_freq_raw) if isinstance(tag_freq_raw, str) else tag_freq_raw
            counter = collections.Counter()
            if isinstance(tag_freq_obj, dict):
                for sub in tag_freq_obj.values():
                    if isinstance(sub, dict):
                        for tag, cnt in sub.items():
                            clean_tag = str(tag).strip()
                            if clean_tag:
                                counter[clean_tag] += int(cnt)
            info["top_tags"] = counter.most_common(15)
        except Exception:
            pass

    return info


def _is_non_residual_projection(key_lower):
    """Return True if layer takes rotated attention/MLP output rather than residual stream."""
    parts = [p for p in re.split(r"[._/]+", key_lower) if p and p != "weight"]
    if not parts:
        return False

    leaf = parts[-1]
    prev = parts[-2] if len(parts) >= 2 else ""

    if leaf in _NON_RESIDUAL_LEAVES:
        return True
    if leaf == "0" and prev in ("to_out", "out_proj"):
        return True
    if leaf == "2" and prev in ("net", "txt_mlp", "img_mlp", "mlp", "ff"):
        return True
    if leaf == "proj" and prev in ("attn", "txt_attn", "img_attn", "self_attn", "cross_attn"):
        return True
    return False


def _extract_block_index(key):
    """Extract numeric diffusion backbone block index (ignores text encoders & txtfusion)."""
    kl = key.lower()
    if any(x in kl for x in (
        "txtfusion", "text_encoder", "text_model", "lora_te",
        "clip_", "t5xxl", "umt5", "qwen", "gemma", "llama",
    )):
        return None
    m = re.search(r"(?:blocks|double_blocks|single_blocks|joint_blocks|transformer_blocks|layers)[._](\d+)\b", kl)
    return int(m.group(1)) if m else None


def _summarize_block_coverage(layers):
    """Format compact contiguous ranges of present diffusion blocks, e.g. '8..12, 18..22 (10 blocks, min=8, max=22)'."""
    indices = sorted({l["block_idx"] for l in layers if l.get("block_idx") is not None})
    if not indices:
        return None, None
    ranges = []
    start = prev = indices[0]
    for idx in indices[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            ranges.append(f"{start}" if start == prev else f"{start}..{prev}")
            start = prev = idx
    ranges.append(f"{start}" if start == prev else f"{start}..{prev}")
    summary = f"{', '.join(ranges)} ({len(indices)} blocks, min={indices[0]}, max={indices[-1]})"
    return summary, indices[0]


def _layer_effective_weight(layer, min_block=None):
    """Compute layer voting weight with exponential depth decay for deep diffusion fallback blocks."""
    w = ROLE_WEIGHTS.get(layer["role"], 0.5) * max(layer["rms"], 1e-6)
    b_idx = layer.get("block_idx")
    if layer["role"] == "diffusion_deep" and b_idx is not None:
        rel_depth = max(0, b_idx - (min_block if min_block is not None else 0))
        w *= math.exp(-0.25 * rel_depth)
    return w


def _classify_layer_role(key, out_dim, in_dim):
    """Classify a LoRA layer's architectural role from its key name."""
    kl = key.lower()

    if any(x in kl for x in ("token_embedding", "embed_tokens", "word_embeddings", "shared.weight")) or kl.endswith("shared"):
        if max(out_dim, in_dim) >= 8000:
            return "token_embed"

    if _is_non_residual_projection(kl):
        return "non_residual"

    is_te = any(
        x in kl for x in (
            "lora_te", "text_encoder", "text_model", "clip_l", "clip_g",
            "t5xxl", "umt5", "cond_stage", "qwen", "gemma", "llama", "te1", "te2",
        )
    )
    if is_te:
        if re.search(r"(layers|block|blocks|resblocks|layer)[._]0\b", kl) or re.search(r"(layers|block|blocks|resblocks|layer)[._]1\b", kl):
            return "text_encoder_early"
        return "text_encoder_deep"

    if (
        ("attn2" in kl or "cross_attn" in kl or "crossattn" in kl)
        and any(x in kl for x in ("to_k", "to_v", ".k.", ".v.", "k_proj", "v_proj", "wk", "wv", "add_k", "add_v"))
    ):
        return "cross_attn_text"

    if "txtfusion" in kl:
        if "projector" in kl:
            return "dit_text_input"
        if re.search(r"layerwise_blocks[._]0\b", kl) and "attn" in kl:
            return "dit_text_input"
        if re.search(r"refiner_blocks[._]0\b", kl) and "attn" in kl:
            return "dit_text_input"
        return "dit_text_secondary"

    if any(
        x in kl for x in (
            "txt_in", "cap_embedder", "context_embedder", "text_embedding",
            "context_refiner", "txt_attn", "text_proj", "txt_proj",
            "cond_proj", "y_embedder", "vector_in",
            "add_q_proj", "add_k_proj", "add_v_proj",
        )
    ):
        return "dit_text_input"

    if any(x in kl for x in ("txt_mlp", "txt_mod")):
        return "dit_text_secondary"

    if re.search(r"(blocks|double_blocks|joint_blocks|transformer_blocks|single_blocks|layers)[._]0\b", kl):
        return "dit_block0"

    if re.search(r"(blocks|double_blocks|joint_blocks|transformer_blocks|single_blocks|layers)[._][12]\b", kl):
        return "dit_joint_early"

    return "diffusion_deep"


def _compute_lowrank_rms(up, down, scale):
    """Exact RMS of (scale * up @ down) via tiny r x r Gram matrices on CPU."""
    try:
        B = up.detach().float()
        A = down.detach().float()
        m, _r = B.shape
        _, n = A.shape
        gb = B.t() @ B
        ga = A @ A.t()
        tr = torch.sum(gb * ga).item()
        frob = abs(scale) * math.sqrt(max(0.0, tr))
        return frob / math.sqrt(max(1, m * n))
    except Exception:
        return 0.0


def _normalize_2d_pair(up, down):
    """Convert 2D or 1x1-conv 4D LoRA pair to oriented (up[out, r], down[r, in])."""
    if up is None or down is None:
        return None, None
    if up.ndim == 4 and up.shape[2] == 1 and up.shape[3] == 1:
        up = up.squeeze(-1).squeeze(-1)
    if down.ndim == 4 and down.shape[2] == 1 and down.shape[3] == 1:
        down = down.squeeze(-1).squeeze(-1)
    if up.ndim != 2 or down.ndim != 2:
        return None, None

    if up.shape[1] == down.shape[0]:
        return up, down
    if down.shape[1] == up.shape[0]:
        return down, up
    return None, None


def _parse_raw_lora_dict(lora_data):
    """Parse raw state_dict into standardized low-rank and diff layer descriptors."""
    suffix_groups = [
        (".lora_up.weight", ".lora_down.weight"),
        (".lora_B.weight", ".lora_A.weight"),
        (".lora.up.weight", ".lora.down.weight"),
        (".lora_linear_layer.up.weight", ".lora_linear_layer.down.weight"),
        (".lora_B.default.weight", ".lora_A.default.weight"),
    ]
    all_suffixes = [s for pair in suffix_groups for s in pair] + [".alpha", ".diff", ".dora_scale", ".lora_mid.weight"]

    base_keys = {}
    for k, v in lora_data.items():
        if not isinstance(v, torch.Tensor):
            continue
        for s in all_suffixes:
            if k.endswith(s):
                base = k[:-len(s)]
                base_keys.setdefault(base, {})[s] = v
                break

    layers = []
    skipped = 0
    for base_k, parts in base_keys.items():
        if ".diff" in parts:
            diff_t = parts[".diff"]
            if diff_t.ndim == 4 and diff_t.shape[2] == 1 and diff_t.shape[3] == 1:
                diff_t = diff_t.squeeze(-1).squeeze(-1)
            if diff_t.ndim == 2:
                out_dim, in_dim = diff_t.shape
                rms = float(diff_t.detach().float().pow(2).mean().sqrt().item())
                if rms > 1e-10:
                    layers.append({
                        "key": base_k,
                        "role": _classify_layer_role(base_k, out_dim, in_dim),
                        "block_idx": _extract_block_index(base_k),
                        "up": None,
                        "down": None,
                        "scale": 1.0,
                        "diff": diff_t.detach(),
                        "in_dim": in_dim,
                        "out_dim": out_dim,
                        "rank": min(out_dim, in_dim),
                        "rms": rms,
                    })
                continue

        up_t, down_t = None, None
        for up_s, down_s in suffix_groups:
            if up_s in parts and down_s in parts:
                up_t, down_t = parts[up_s], parts[down_s]
                break

        if up_t is None or down_t is None:
            skipped += 1
            continue

        up_2d, down_2d = _normalize_2d_pair(up_t, down_t)
        if up_2d is None:
            skipped += 1
            continue

        rank = down_2d.shape[0]
        alpha_t = parts.get(".alpha")
        if alpha_t is not None:
            alpha_val = float(alpha_t.item()) if isinstance(alpha_t, torch.Tensor) else float(alpha_t)
            scale = alpha_val / max(1, rank)
        else:
            scale = 1.0

        rms = _compute_lowrank_rms(up_2d, down_2d, scale)
        if rms <= 1e-10:
            continue

        out_dim, in_dim = up_2d.shape[0], down_2d.shape[1]
        layers.append({
            "key": base_k,
            "role": _classify_layer_role(base_k, out_dim, in_dim),
            "block_idx": _extract_block_index(base_k),
            "up": up_2d.detach(),
            "down": down_2d.detach(),
            "scale": scale,
            "diff": None,
            "in_dim": in_dim,
            "out_dim": out_dim,
            "rank": rank,
            "rms": rms,
        })

    return layers, skipped


def _extract_layers_from_patcher(patcher, prefix_hint=""):
    """Extract LoRA / diff patches directly from ComfyUI ModelPatcher.patches."""
    if patcher is None or not hasattr(patcher, "patches") or not patcher.patches:
        return [], 0

    grouped_lowrank = collections.defaultdict(list)
    grouped_diff = collections.defaultdict(list)
    skipped = 0

    for raw_key, patch_list in patcher.patches.items():
        key_str = raw_key[0] if isinstance(raw_key, tuple) and len(raw_key) > 0 else str(raw_key)
        clean_key = key_str[:-7] if key_str.endswith(".weight") else key_str
        if prefix_hint and not clean_key.lower().startswith(prefix_hint):
            tagged_key = f"{prefix_hint}.{clean_key}"
        else:
            tagged_key = clean_key

        for patch in patch_list:
            try:
                strength_patch = float(patch[0])
                patch_data = patch[1]
                strength_model = float(patch[2]) if len(patch) > 2 else 1.0
                offset = patch[3] if len(patch) > 3 else None
                strength = strength_patch * strength_model
                if abs(strength) < 1e-8:
                    continue

                if hasattr(patch_data, "weights") and isinstance(patch_data.weights, tuple):
                    patch_weights = patch_data.weights
                elif isinstance(patch_data, tuple) and len(patch_data) >= 2 and isinstance(patch_data[0], str):
                    patch_weights = patch_data[1]
                else:
                    patch_weights = patch_data

                if hasattr(patch_weights, "weights") and isinstance(patch_weights.weights, tuple):
                    patch_weights = patch_weights.weights

                if not isinstance(patch_weights, (tuple, list)):
                    skipped += 1
                    continue

                off_tag = (
                    (int(offset[0]), int(offset[1]), int(offset[2]))
                    if isinstance(offset, tuple) and len(offset) == 3
                    else None
                )
                if off_tag is not None and off_tag[0] == 1:
                    skipped += 1
                    continue

                if len(patch_weights) == 1 and isinstance(patch_weights[0], torch.Tensor):
                    d = patch_weights[0].detach()
                    if d.ndim == 4 and d.shape[2] == 1 and d.shape[3] == 1:
                        d = d.squeeze(-1).squeeze(-1)
                    if d.ndim == 2:
                        grouped_diff[(tagged_key, off_tag)].append(d.float() * strength)
                    else:
                        skipped += 1
                elif len(patch_weights) >= 2:
                    up_t = patch_weights[0]
                    down_t = patch_weights[1]
                    alpha_val = patch_weights[2] if len(patch_weights) >= 3 else None
                    mid_t = patch_weights[3] if len(patch_weights) >= 4 else None
                    if mid_t is not None:
                        skipped += 1
                        continue
                    up_2d, down_2d = _normalize_2d_pair(up_t, down_t)
                    if up_2d is None:
                        skipped += 1
                        continue
                    rank = down_2d.shape[0]
                    if alpha_val is not None:
                        a_float = float(alpha_val.item()) if isinstance(alpha_val, torch.Tensor) else float(alpha_val)
                        scale = (a_float / max(1, rank)) * strength
                    else:
                        scale = strength
                    grouped_lowrank[(tagged_key, off_tag)].append((up_2d.detach(), down_2d.detach(), scale))
                else:
                    skipped += 1
            except Exception:
                skipped += 1

    layers = []
    for (key, _off_tag), items in grouped_lowrank.items():
        try:
            by_shape = collections.defaultdict(list)
            for up_2d, down_2d, sc in items:
                by_shape[(up_2d.shape[0], down_2d.shape[1])].append((up_2d, down_2d, sc))
            for (out_dim, in_dim), sub_items in by_shape.items():
                if len(sub_items) == 1:
                    up_c, down_c, sc = sub_items[0]
                else:
                    up_c = torch.cat([u.float() * s for u, _, s in sub_items], dim=1)
                    down_c = torch.cat([d.float() for _, d, _ in sub_items], dim=0)
                    sc = 1.0
                rms = _compute_lowrank_rms(up_c, down_c, sc)
                if rms <= 1e-10:
                    continue
                layers.append({
                    "key": key,
                    "role": _classify_layer_role(key, out_dim, in_dim),
                    "block_idx": _extract_block_index(key),
                    "up": up_c,
                    "down": down_c,
                    "scale": sc,
                    "diff": None,
                    "in_dim": in_dim,
                    "out_dim": out_dim,
                    "rank": down_c.shape[0],
                    "rms": rms,
                })
        except Exception:
            skipped += 1

    for (key, _off_tag), diffs in grouped_diff.items():
        try:
            d_sum = sum(diffs)
            out_dim, in_dim = d_sum.shape
            rms = float(d_sum.pow(2).mean().sqrt().item())
            if rms <= 1e-10:
                continue
            layers.append({
                "key": key,
                "role": _classify_layer_role(key, out_dim, in_dim),
                "block_idx": _extract_block_index(key),
                "up": None,
                "down": None,
                "scale": 1.0,
                "diff": d_sum,
                "in_dim": in_dim,
                "out_dim": out_dim,
                "rank": min(out_dim, in_dim),
                "rms": rms,
            })
        except Exception:
            skipped += 1

    return layers, skipped


# ---------------------------------------------------------------------------
# CLIP / Tokenizer Introspection, Exact Span Isolation & Disk Caching
# ---------------------------------------------------------------------------

def _discover_clip_components(clip):
    """Discover all sub-tokenizers and input nn.Embedding tables inside a ComfyUI CLIP."""
    tokenizers = {}
    embeddings = []

    if clip is None:
        return tokenizers, embeddings

    visited = set()

    def _walk_tok(obj, name_prefix, depth=0):
        if obj is None or id(obj) in visited or depth > 3:
            return
        visited.add(id(obj))

        hf_tok = getattr(obj, "tokenizer", None)
        if hf_tok is not None and (hasattr(hf_tok, "get_vocab") or hasattr(hf_tok, "vocab_size")):
            try:
                vocab = hf_tok.get_vocab() if hasattr(hf_tok, "get_vocab") else {}
                vsize = len(vocab) if vocab else int(getattr(hf_tok, "vocab_size", 0))
                if vsize >= 1000:
                    tokenizers[name_prefix or "default"] = {
                        "wrapper": obj,
                        "hf_tok": hf_tok,
                        "vocab_size": vsize,
                    }
            except Exception:
                pass

        if hasattr(obj, "__dict__"):
            for attr, val in vars(obj).items():
                if attr.startswith("_") or attr == "tokenizer":
                    continue
                if isinstance(val, (int, float, str, bool, bytes, list, dict, tuple)):
                    continue
                sub_name = f"{name_prefix}.{attr}" if name_prefix else attr
                _walk_tok(val, sub_name, depth + 1)

    _walk_tok(getattr(clip, "tokenizer", None), "")

    csm = getattr(clip, "cond_stage_model", None)
    if csm is not None and isinstance(csm, nn.Module):
        for mod_name, mod in csm.named_modules():
            if isinstance(mod, nn.Embedding):
                if mod.num_embeddings >= 8000 and mod.embedding_dim >= 256:
                    embeddings.append({
                        "name": mod_name,
                        "num_embeddings": mod.num_embeddings,
                        "dim": mod.embedding_dim,
                        "module": mod,
                    })

    return tokenizers, embeddings


def _match_tokenizer_to_embedding(emb_info, tokenizers):
    """Match an nn.Embedding table to its corresponding sub-tokenizer."""
    if not tokenizers:
        return None
    emb_name = emb_info["name"].lower()
    emb_v = emb_info["num_embeddings"]

    best_tok = None
    best_score = -1
    for tname, tinfo in tokenizers.items():
        score = 0
        tv = tinfo["vocab_size"]
        if tv == emb_v:
            score += 10
        elif abs(tv - emb_v) <= 512:
            score += 6
        elif abs(tv - emb_v) <= 2048:
            score += 2
        else:
            continue

        short_t = tname.split(".")[-1].lower()
        if short_t and short_t in emb_name:
            score += 5

        if score > best_score:
            best_score = score
            best_tok = (tname, tinfo)

    return best_tok


def _decode_token_id(hf_tok, idx, inv_vocab=None):
    """Decode a single token ID into a readable string."""
    try:
        if hasattr(hf_tok, "decode"):
            s = hf_tok.decode([int(idx)], skip_special_tokens=False)
            if s is not None:
                return s.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    except Exception:
        pass
    if inv_vocab and int(idx) in inv_vocab:
        raw = str(inv_vocab[int(idx)])
        return raw.replace("</w>", "").replace("Ġ", " ").replace("▁", " ")
    return f"<id:{idx}>"


def _is_clean_word(text):
    """Return True if decoded token looks like a meaningful human word/tag."""
    s = text.strip()
    if len(s) < 2 or len(s) > 28:
        return False
    if s.startswith("<") and s.endswith(">"):
        return False
    if any(ord(c) < 32 for c in s):
        return False
    alpha_cnt = sum(1 for c in s if c.isalpha())
    if alpha_cnt < 2:
        return False
    if s.lower() in STOP_WORDS:
        return False
    return True


def _encode_clip_single(clip, text):
    """Encode a single text string through ComfyUI CLIP, returning (cond, pooled, tokens)."""
    tokens = clip.tokenize(text)
    try:
        out = clip.encode_from_tokens(tokens, return_pooled=True, return_dict=True)
        cond = out.get("cond", None)
        pooled = out.get("pooled_output", None)
    except TypeError:
        cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
    return cond, pooled, tokens


def _extract_token_id_list(tokens_dict, target_seq_len):
    """Extract the flat list of integer token IDs matching target_seq_len if possible."""
    if not isinstance(tokens_dict, dict):
        return None
    fallback = None
    for val in tokens_dict.values():
        if isinstance(val, list) and len(val) > 0 and isinstance(val[0], list):
            ids = [int(item[0]) if isinstance(item, (tuple, list)) else int(item) for item in val[0]]
            if len(ids) == target_seq_len:
                return ids
            if fallback is None:
                fallback = ids
    return fallback


def _strip_trailing_pads(ids):
    """Trim repeated trailing pad/EOS tokens (e.g., CLIP 77-token or T5 256-token padding)."""
    n = len(ids)
    if n <= 2:
        return ids
    last_id = ids[-1]
    end = n
    while end > 1 and ids[end - 1] == last_id:
        end -= 1
    if n - end >= 2:
        return ids[:end]
    return ids


def _extract_concept_vector(cond, tokens, empty_ids, empty_seq=None):
    """
    Isolate exact concept token representations from CLIP / T5 / Qwen / Gemma hidden states.
    Returns (vec_1d_cpu, (start_idx, end_idx, seq_len)).
    """
    if cond.ndim == 3:
        seq = cond[0].detach().float().cpu()
    elif cond.ndim == 2:
        seq = cond.detach().float().cpu()
    else:
        flat = cond.reshape(-1).detach().float().cpu()
        return flat, (0, 1, 1)

    seq_len = seq.shape[0]
    ids = _extract_token_id_list(tokens, seq_len)

    s, e, n_tok = 0, seq_len, seq_len
    ids_clean = None
    if ids is not None and len(ids) > 0:
        ids_clean = _strip_trailing_pads(ids)
        active_end = len(ids_clean)
        if empty_ids is not None and len(empty_ids) > 0:
            ref_clean = _strip_trailing_pads(empty_ids)
            s = 0
            lim_p = min(active_end, len(ref_clean))
            while s < lim_p and ids_clean[s] == ref_clean[s]:
                s += 1

            e = active_end
            ref_e = len(ref_clean)
            while e > s and ref_e > s and ids_clean[e - 1] == ref_clean[ref_e - 1]:
                e -= 1
                ref_e -= 1

            if e <= s:
                s = max(0, min(s, active_end - 1))
                e = min(active_end, s + 1)
        else:
            s = 1 if active_end > 2 else 0
            e = active_end
        n_tok = max(1, e - s)

    start_idx, end_idx = 0, seq_len

    if ids is not None and (seq_len == len(ids) or (ids_clean is not None and seq_len == len(ids_clean))):
        start_idx, end_idx = s, e
    elif empty_seq is not None and empty_seq.ndim == 2 and empty_seq.shape[1] == seq.shape[1]:
        cmp_len = min(seq_len, empty_seq.shape[0])
        div_idx = None
        for i in range(cmp_len):
            diff_norm = float(torch.linalg.norm(seq[i] - empty_seq[i]).item())
            base_norm = float(torch.linalg.norm(empty_seq[i]).item()) + 1e-6
            if diff_norm > 1e-3 * base_norm:
                div_idx = i
                break

        if div_idx is not None:
            start_idx = div_idx
            end_idx = min(seq_len, div_idx + n_tok)
        elif seq_len > empty_seq.shape[0]:
            start_idx = empty_seq.shape[0]
            end_idx = min(seq_len, start_idx + n_tok)
        else:
            left_trim = max(0, (len(ids) if ids is not None else seq_len) - seq_len)
            start_idx = max(0, s - left_trim)
            end_idx = max(start_idx + 1, min(seq_len, e - left_trim))
    elif ids is not None and len(ids) > seq_len:
        left_trim = len(ids) - seq_len
        start_idx = max(0, s - left_trim)
        end_idx = max(start_idx + 1, min(seq_len, e - left_trim))

    start_idx = max(0, min(start_idx, seq_len - 1))
    end_idx = max(start_idx + 1, min(end_idx, seq_len))

    vec = seq[start_idx:end_idx].mean(dim=0)
    return vec, (start_idx, end_idx, seq_len)


def _assemble_concept_bank(probe_mode):
    """Build deduplicated (concepts, categories) lists from visual concept banks."""
    concepts = []
    categories = []
    seen = set()

    for cat, items in CORE_CONCEPTS.items():
        for item in items:
            low = item.lower()
            if low not in seen:
                seen.add(low)
                concepts.append(item)
                categories.append(cat)

    if probe_mode.startswith("deep"):
        for cat, items in EXTENDED_VISUAL_CONCEPTS.items():
            for item in items:
                low = item.lower()
                if low not in seen:
                    seen.add(low)
                    concepts.append(item)
                    categories.append(cat)

    return concepts, categories


def _compute_clip_fingerprint(clip, tokenizers, cond_dim, pooled_dim, probe_mode, concepts):
    """Build a deterministic cache fingerprint covering encoder identity and exact concept list."""
    csm_name = type(getattr(clip, "cond_stage_model", None)).__name__
    tok_name = type(getattr(clip, "tokenizer", None)).__name__
    tok_sig = sorted((k, v["vocab_size"]) for k, v in tokenizers.items())
    bank_hash = hashlib.sha256("\n".join(concepts).encode("utf-8")).hexdigest()[:12]
    sig_str = json.dumps({
        "ver": CACHE_VERSION,
        "csm": csm_name,
        "tok": tok_name,
        "tok_sig": tok_sig,
        "cond_dim": int(cond_dim),
        "pooled_dim": int(pooled_dim) if pooled_dim else 0,
        "mode": probe_mode,
        "bank": bank_hash,
    }, sort_keys=True)
    return hashlib.sha256(sig_str.encode("utf-8")).hexdigest()[:16]


def _build_or_load_probe_bank(clip, tokenizers, probe_mode, use_disk_cache):
    """Return cached or freshly encoded probe bank (bare concepts, no photography template bias)."""
    empty_cond, empty_pooled, empty_tokens = _encode_clip_single(clip, "")
    cond_dim = int(empty_cond.shape[-1])
    pooled_dim = int(empty_pooled.shape[-1]) if isinstance(empty_pooled, torch.Tensor) else 0

    empty_seq = empty_cond[0].detach().float().cpu() if empty_cond.ndim == 3 else empty_cond.detach().float().cpu()
    empty_ids = _extract_token_id_list(empty_tokens, empty_seq.shape[0])

    sample_word = "watercolor"
    sc, _, stoks = _encode_clip_single(clip, sample_word)
    _, sample_span = _extract_concept_vector(sc, stoks, empty_ids, empty_seq=empty_seq)

    concepts, categories = _assemble_concept_bank(probe_mode)
    fp = _compute_clip_fingerprint(clip, tokenizers, cond_dim, pooled_dim, probe_mode, concepts)
    meta_path = os.path.join(CACHE_DIR, f"probe_{fp}.json")
    tensor_path = os.path.join(CACHE_DIR, f"probe_{fp}.safetensors")

    if use_disk_cache and HAS_SAFETENSORS and os.path.isfile(meta_path) and os.path.isfile(tensor_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            tensors = st_load_file(tensor_path, device="cpu")
            cond_mat = tensors["cond"].float()
            pooled_mat = tensors["pooled"].float() if "pooled" in tensors else None
            if cond_mat.shape[0] == len(meta["concepts"]) and cond_mat.shape[1] == cond_dim:
                return {
                    "concepts": meta["concepts"],
                    "categories": meta["categories"],
                    "cond": cond_mat,
                    "pooled": pooled_mat,
                    "cond_dim": cond_dim,
                    "pooled_dim": pooled_dim,
                    "empty_ids": empty_ids,
                    "empty_seq": empty_seq,
                    "sample_span": (sample_word, sample_span),
                    "cache_hit": True,
                }
        except Exception:
            pass

    total = len(concepts)
    pbar = comfy.utils.ProgressBar(total)
    cond_vecs = []
    pooled_vecs = []

    print(f"[Trolljump Token Probe] Building probe cache {CACHE_VERSION} ({total} visual concepts, cond_dim={cond_dim})...")
    with torch.no_grad():
        for concept in concepts:
            c, p, toks = _encode_clip_single(clip, concept)
            vec, _ = _extract_concept_vector(c, toks, empty_ids, empty_seq=empty_seq)
            cond_vecs.append(vec)
            if isinstance(p, torch.Tensor):
                pooled_vecs.append(p.reshape(-1).float().detach().cpu())
            pbar.update(1)

    cond_mat = torch.stack(cond_vecs, dim=0)
    pooled_mat = torch.stack(pooled_vecs, dim=0) if len(pooled_vecs) == total else None

    if use_disk_cache and HAS_SAFETENSORS:
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            save_dict = {"cond": cond_mat.half().contiguous()}
            if pooled_mat is not None:
                save_dict["pooled"] = pooled_mat.half().contiguous()
            st_save_file(save_dict, tensor_path)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({"concepts": concepts, "categories": categories}, f)
        except Exception as e:
            print(f"[Trolljump Token Probe] Warning: Could not save disk cache: {e}")

    return {
        "concepts": concepts,
        "categories": categories,
        "cond": cond_mat,
        "pooled": pooled_mat,
        "cond_dim": cond_dim,
        "pooled_dim": pooled_dim,
        "empty_ids": empty_ids,
        "empty_seq": empty_seq,
        "sample_span": (sample_word, sample_span),
        "cache_hit": False,
    }


# ---------------------------------------------------------------------------
# DiT Text Projector Auto-Detection & Safe Float32 Execution
# ---------------------------------------------------------------------------

def _get_nested_attr(obj, path):
    cur = obj
    for part in path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def _to_fp32_tensor(t, device, scale=None):
    """Safely detach, dequantize (if quantized/FP8), and cast a weight tensor to fp32."""
    if t is None:
        return None
    w = t.detach()
    if w.device.type == "meta":
        raise RuntimeError("Weight tensor is on meta device")
    if hasattr(w, "dequantize"):
        try:
            w = w.dequantize()
        except Exception:
            pass
    w = w.to(device=device, dtype=torch.float32)
    if scale is not None and isinstance(scale, torch.Tensor):
        try:
            s = scale.detach().to(device=device, dtype=torch.float32)
            w = w * s
        except Exception:
            pass
    return w


def _infer_module_in_dim(mod):
    """Infer the expected input feature dimension of a Linear or Sequential projector."""
    if isinstance(mod, nn.Linear):
        return int(mod.in_features)
    if hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor) and mod.weight.ndim == 2:
        return int(mod.weight.shape[1])
    if isinstance(mod, nn.Sequential):
        for child in mod:
            d = _infer_module_in_dim(child)
            if d is not None:
                return d
    if hasattr(mod, "in_layer"):
        return _infer_module_in_dim(mod.in_layer)
    return None


def _eval_module_fp32(mod, x_dev):
    """Evaluate common projector modules in fp32 without mutating model weights or failing on CPU/FP8."""
    if isinstance(mod, nn.Sequential):
        h = x_dev
        for child in mod:
            h = _eval_module_fp32(child, h)
        return h

    cls_name = type(mod).__name__.lower()

    if isinstance(mod, nn.Linear) or (
        "linear" in cls_name and hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor) and mod.weight.ndim == 2
    ):
        scale = getattr(mod, "scale_weight", getattr(mod, "weight_scale", None))
        w = _to_fp32_tensor(mod.weight, x_dev.device, scale=scale)
        b = _to_fp32_tensor(getattr(mod, "bias", None), x_dev.device)
        return F.linear(x_dev, w, b)

    if "rmsnorm" in cls_name:
        eps = float(getattr(mod, "eps", getattr(mod, "variance_epsilon", 1e-6)))
        rms = torch.rsqrt(x_dev.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = x_dev * rms
        w_raw = getattr(mod, "weight", None)
        if w_raw is not None:
            w = _to_fp32_tensor(w_raw, x_dev.device)
            out = out * w
        return out

    if isinstance(mod, nn.LayerNorm) or "layernorm" in cls_name:
        eps = float(getattr(mod, "eps", 1e-5))
        norm_shape = tuple(getattr(mod, "normalized_shape", (x_dev.shape[-1],)))
        w = _to_fp32_tensor(getattr(mod, "weight", None), x_dev.device)
        b = _to_fp32_tensor(getattr(mod, "bias", None), x_dev.device)
        return F.layer_norm(x_dev, norm_shape, w, b, eps)

    if isinstance(mod, nn.Dropout):
        return x_dev
    if isinstance(mod, (nn.SiLU, nn.GELU, nn.ReLU, nn.Tanh, nn.Identity, nn.Mish)):
        return mod(x_dev)

    if hasattr(mod, "in_layer") and hasattr(mod, "out_layer"):
        h = _eval_module_fp32(mod.in_layer, x_dev)
        act = getattr(mod, "silu", F.silu)
        h = act(h)
        return _eval_module_fp32(mod.out_layer, h)

    params = list(mod.parameters())
    if params:
        ref = params[0]
        if ref.device.type == "meta":
            raise RuntimeError("Module parameters are on meta device")
        work_dtype = ref.dtype if ref.dtype in (torch.float32, torch.float16, torch.bfloat16) else torch.float32
        yb = mod(x_dev.to(device=ref.device, dtype=work_dtype))
    else:
        yb = mod(x_dev)

    if isinstance(yb, (tuple, list)):
        yb = yb[0]
    return yb.to(device=x_dev.device, dtype=torch.float32)


def _run_module_safely(mod, x_cpu, compute_device):
    """Run a projector module in fp32 batches on compute_device, returning (tensor, error_str)."""
    chunks = []
    batch_size = 256
    with torch.no_grad():
        for i in range(0, x_cpu.shape[0], batch_size):
            xb = x_cpu[i:i + batch_size].to(device=compute_device, dtype=torch.float32)
            try:
                yb = _eval_module_fp32(mod, xb)
            except Exception as e1:
                try:
                    yb = _eval_module_fp32(mod, xb.unsqueeze(1)).squeeze(1)
                except Exception:
                    return None, f"{type(e1).__name__}: {e1}"
            if not isinstance(yb, torch.Tensor):
                return None, f"Returned non-tensor type {type(yb).__name__}"
            chunks.append(yb.float().detach().cpu())
    return torch.cat(chunks, dim=0), None


def _prepare_probe_slices(X_2d, split_k, proj_mod, compute_device):
    """Reshape [M, K*d] -> [M, K, d] and optionally project each slice via proj_mod."""
    M, D = X_2d.shape
    if split_k > 1:
        sub_d = D // split_k
        slices = X_2d.reshape(M, split_k, sub_d)
    else:
        slices = X_2d.unsqueeze(1)

    if proj_mod is not None:
        K = slices.shape[1]
        flat = slices.reshape(M * K, slices.shape[2])
        proj_flat, err = _run_module_safely(proj_mod, flat, compute_device)
        if err is not None or proj_flat is None:
            return None, err
        slices = proj_flat.reshape(M, K, proj_flat.shape[1])

    return slices, None


def _find_and_project_via_model(model, X_cpu, target_dims, compute_device):
    """Locate a text projector in model.diffusion_model mapping X_cpu (or its K slices) -> target_dims."""
    debug_notes = []
    if model is None or X_cpu is None or not target_dims:
        return None, None, 1, None, debug_notes

    dm = getattr(getattr(model, "model", None), "diffusion_model", None)
    if dm is None:
        debug_notes.append("MODEL connected, but model.model.diffusion_model was not found.")
        return None, None, 1, None, debug_notes

    src_dim = X_cpu.shape[1]
    candidate_paths = [
        "cap_embedder",
        "txt_in",
        "context_embedder",
        "txtfusion.projector",
        "text_embedding",
        "txt_proj",
        "text_proj",
        "cond_proj",
        "y_embedder",
        "vector_in",
    ]

    tested = set()
    candidates = []
    for path in candidate_paths:
        mod = _get_nested_attr(dm, path)
        if mod is not None and isinstance(mod, nn.Module):
            candidates.append((path, mod))
            tested.add(id(mod))

    for name, mod in dm.named_children():
        if id(mod) in tested:
            continue
        in_d = _infer_module_in_dim(mod)
        if in_d is not None and (in_d == src_dim or (in_d >= 512 and src_dim % in_d == 0 and 2 <= src_dim // in_d <= 32)):
            candidates.append((name, mod))
            tested.add(id(mod))

    text_hints = ("cap", "txt", "text", "cond", "context", "prompt", "y_embed", "projector")
    for name, mod in dm.named_modules():
        if not name or id(mod) in tested:
            continue
        nl = name.lower()
        if not any(h in nl for h in text_hints):
            continue
        if isinstance(mod, (nn.Linear, nn.Sequential)):
            in_d = _infer_module_in_dim(mod)
            if in_d is not None and (in_d == src_dim or (in_d >= 512 and src_dim % in_d == 0 and 2 <= src_dim // in_d <= 32)):
                candidates.append((name, mod))
                tested.add(id(mod))

    dummy = X_cpu[:2]
    for path, mod in candidates:
        in_d = _infer_module_in_dim(mod)
        split_k = 1
        if in_d is not None and in_d != src_dim and in_d >= 512 and src_dim % in_d == 0 and 2 <= src_dim // in_d <= 32:
            split_k = src_dim // in_d

        test_slices, err = _prepare_probe_slices(dummy, split_k, mod, compute_device)
        if err is not None:
            debug_notes.append(f"Projector '{path}' failed: {err}")
            continue
        if test_slices is not None and test_slices.ndim == 3 and test_slices.shape[2] in target_dims:
            full_slices, full_err = _prepare_probe_slices(X_cpu, split_k, mod, compute_device)
            if full_err is None and full_slices is not None:
                return full_slices, path, split_k, mod, debug_notes
            debug_notes.append(f"Projector '{path}' batch run failed: {full_err}")
        elif test_slices is not None:
            debug_notes.append(
                f"Projector '{path}' output dim={test_slices.shape[-1]} not in target dims {sorted(target_dims)[:6]}"
            )

    if not candidates:
        child_names = [f"{n}({type(m).__name__})" for n, m in list(dm.named_children())[:12]]
        debug_notes.append(f"No text projector found in {type(dm).__name__}. Top-level children: {', '.join(child_names)}")

    return None, None, 1, None, debug_notes


# ---------------------------------------------------------------------------
# Multi-Algorithm Subspace Probing Math (Spectral SVD, ZCA Whitening, Consensus)
# ---------------------------------------------------------------------------

def _fit_soft_zca_whitener(X_cpu, device):
    """
    Fit regularized ZCA shrinkage whitening on centered concept matrix X_c = X - mu,
    re-anchored to mu so sign polarity is preserved while LLM hubness axes are compressed.
    """
    N, D = X_cpu.shape
    if N < 10:
        return X_cpu, None

    with torch.no_grad():
        X_dev = X_cpu.to(device=device, dtype=torch.float32)
        mu = X_dev.mean(dim=0, keepdim=True)
        Xc = X_dev - mu
        orig_frob = float(torch.linalg.norm(Xc).item())
        if orig_frob <= 1e-8:
            return X_cpu, None

        try:
            U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        except Exception:
            U, S, Vh = torch.linalg.svd(Xc.cpu(), full_matrices=False)
            U, S, Vh = U.to(device), S.to(device), Vh.to(device)

        S_sq = S.pow(2)
        s0_sq = float(S_sq[0].item())
        if s0_sq <= 1e-10:
            return X_cpu, None

        active_modes = min(len(S_sq), 64)
        lam = max(float(torch.median(S_sq[:active_modes]).item()), 1e-4 * s0_sq)

        S_new = S / torch.sqrt(S_sq + lam)
        new_frob = float(torch.linalg.norm(S_new).item())
        norm_scale = orig_frob / max(new_frob, 1e-8)

        Xc_white = (U * (S_new * norm_scale).unsqueeze(0)) @ Vh
        X_white = (mu + Xc_white).detach().cpu()

        valid_mask = S > (1e-5 * float(S[0].item()))
        mode_mult = torch.where(valid_mask, (S_new / (S + 1e-8)) * norm_scale, torch.zeros_like(S))
        perp_mult = max(0.25, min(2.0, (1.0 / math.sqrt(lam)) * norm_scale))

        whitener = {
            "mu": mu.detach().cpu(),
            "Vh": Vh.detach().cpu(),
            "mode_mult": mode_mult.detach().cpu(),
            "perp_mult": float(perp_mult),
        }
        return X_white, whitener


def _apply_soft_zca_whitener(vec_2d_cpu, whitener):
    """Apply pre-fitted ZCA shrinkage whitening to an unseen [M, D] tensor."""
    if whitener is None:
        return vec_2d_cpu
    with torch.no_grad():
        mu = whitener["mu"]
        Vh = whitener["Vh"]
        mode_mult = whitener["mode_mult"]
        perp_mult = whitener["perp_mult"]

        vc = vec_2d_cpu.float() - mu
        coeffs = vc @ Vh.t()
        v_perp = vc - coeffs @ Vh
        vc_white = (coeffs * mode_mult.unsqueeze(0)) @ Vh + perp_mult * v_perp
        return mu + vc_white


def _build_spectral_operator(layer, device, energy_frac=0.75, max_modes=4):
    """
    Extract exact top-k right singular modes W_eff = Sigma_k V_k^T (shape [k, in_dim])
    of a LoRA layer without materializing full delta_W. Discards noisy rank tail.
    """
    with torch.no_grad():
        if layer["diff"] is not None:
            W = layer["diff"].to(device=device, dtype=torch.float32)
            q = min(max_modes + 4, min(W.shape[0], W.shape[1]))
            if q <= 0:
                return None
            try:
                _, S, V = torch.svd_lowrank(W, q=q, niter=2)
                Vh = V.t()
            except Exception:
                _, S, Vh = torch.linalg.svd(W.cpu(), full_matrices=False)
                S, Vh = S.to(device), Vh.to(device)
        else:
            B = layer["up"].to(device=device, dtype=torch.float32) * float(layer["scale"])
            A = layer["down"].to(device=device, dtype=torch.float32)
            G_B = B.t() @ B
            evals, evecs = torch.linalg.eigh(G_B)
            evals = evals.clamp_min(0.0)
            M = (torch.sqrt(evals).unsqueeze(1) * evecs.t()) @ A
            try:
                _, S, Vh = torch.linalg.svd(M, full_matrices=False)
            except Exception:
                _, S, Vh = torch.linalg.svd(M.cpu(), full_matrices=False)
                S, Vh = S.to(device), Vh.to(device)

        if S.numel() == 0 or float(S[0].item()) <= 1e-10:
            return None

        S_sq = S.pow(2)
        total_e = float(S_sq.sum().item())
        if total_e <= 1e-12:
            return None

        cum_e = torch.cumsum(S_sq, dim=0) / total_e
        k = int(torch.searchsorted(cum_e, torch.tensor(energy_frac, device=S.device)).item()) + 1
        k = max(1, min(k, max_modes, int(S.numel())))
        W_eff = (S[:k].unsqueeze(1) * Vh[:k]).detach().cpu()
        return W_eff


def _score_layer_gain(layer, X_dev, X_norm, spectral_op_dev=None):
    """Compute exact unit-normalized activation gain ||Op(x)||_2 / ||x||_2 for one layer."""
    eps = 1e-8
    if spectral_op_dev is not None:
        y = X_dev @ spectral_op_dev.t()
        return torch.linalg.norm(y, dim=-1) / (X_norm + eps)

    if layer["diff"] is not None:
        W = layer["diff"].to(device=X_dev.device, dtype=torch.float32)
        y = X_dev @ W.t()
        return torch.linalg.norm(y, dim=-1) / (X_norm + eps)

    B = layer["up"].to(device=X_dev.device, dtype=torch.float32) * float(layer["scale"])
    A = layer["down"].to(device=X_dev.device, dtype=torch.float32)
    G_B = B.t() @ B

    Z = X_dev @ A.t()
    sq = torch.sum((Z @ G_B) * Z, dim=-1).clamp_min(0.0)
    return torch.sqrt(sq) / (X_norm + eps)


def _compile_spectral_ops(layers, device, use_spectral):
    """Precompile top-k SVD operators once across all layers when spectral mode is active."""
    if not use_spectral:
        return [None] * len(layers)
    return [_build_spectral_operator(l, device) for l in layers]


def _probe_subspace(layers, X_cpu, device, method="consensus_spectral", spectral_ops=None, chunk_size=4096):
    """
    Aggregate sign-preserving Z-scores, Lift, and Cross-Layer Agreement (%) across layers for [N, d].
    Supports: consensus_spectral, whitened_zca, spectral_svd, raw_gain.
    """
    if not layers or X_cpu is None or X_cpu.shape[0] == 0:
        return None

    use_spectral = method in ("spectral_svd", "consensus_spectral")
    use_consensus = method == "consensus_spectral"
    use_whitening = method == "whitened_zca"

    if spectral_ops is None:
        spectral_ops = _compile_spectral_ops(layers, device, use_spectral)

    whitener = None
    X_work = X_cpu
    if use_whitening:
        X_work, whitener = _fit_soft_zca_whitener(X_cpu, device)

    N = X_work.shape[0]
    total_weight = 0.0
    agg_z = torch.zeros(N, dtype=torch.float64)
    agg_raw = torch.zeros(N, dtype=torch.float64)
    agg_lift = torch.zeros(N, dtype=torch.float64)
    agg_agree = torch.zeros(N, dtype=torch.float64)
    mean_raw_weighted = 0.0

    b_indices = [l["block_idx"] for l in layers if l.get("block_idx") is not None]
    min_block = min(b_indices) if b_indices else None

    with torch.no_grad():
        for layer, spec_op_cpu in zip(layers, spectral_ops):
            w = _layer_effective_weight(layer, min_block)
            spec_op_dev = spec_op_cpu.to(device=device, dtype=torch.float32) if spec_op_cpu is not None else None

            raw_parts = []
            for start in range(0, N, chunk_size):
                end = min(N, start + chunk_size)
                xb = X_work[start:end].to(device=device, dtype=torch.float32)
                xn = torch.linalg.norm(xb, dim=-1).clamp_min(1e-8)
                rg = _score_layer_gain(layer, xb, xn, spectral_op_dev=spec_op_dev)
                raw_parts.append(rg.cpu().double())

            raw_vec = torch.cat(raw_parts, dim=0)
            layer_mean = float(raw_vec.mean().item())
            layer_std = float(raw_vec.std().item())
            if layer_mean <= 1e-10:
                continue

            z_vec = (raw_vec - layer_mean) / max(layer_std, 1e-10)
            lift_vec = raw_vec / max(layer_mean, 1e-10)

            z_vote = 2.5 * torch.tanh(z_vec / 2.5) if use_consensus else z_vec

            agg_z += z_vote * w
            agg_raw += raw_vec * w
            agg_lift += lift_vec * w
            agg_agree += (z_vec > 0.25).double() * w
            mean_raw_weighted += layer_mean * w
            total_weight += w

    if total_weight <= 0:
        return None

    agg_z /= total_weight
    agg_raw /= total_weight
    agg_lift /= total_weight
    agree_pct = 100.0 * (agg_agree / total_weight)
    baseline_raw = mean_raw_weighted / total_weight

    final_z = (agg_z - agg_z.mean()) / agg_z.std().clamp_min(1e-8)
    raw_std = float(agg_raw.std().item())
    selectivity_cv = 100.0 * raw_std / max(baseline_raw, 1e-8)

    return {
        "z_scores": final_z,
        "raw_scores": agg_raw,
        "lifts": agg_lift,
        "agree_pct": agree_pct,
        "baseline_raw": baseline_raw,
        "raw_std": raw_std,
        "selectivity_cv": selectivity_cv,
        "whitener": whitener,
        "spectral_ops": spectral_ops,
    }


def _probe_subspace_multislice(layers, X_slices_cpu, device, method="consensus_spectral", chunk_size=4096):
    """Probe [N, K, d] multi-layer LLM embeddings with robust cross-slice aggregation."""
    if not layers or X_slices_cpu is None or X_slices_cpu.shape[0] == 0:
        return None

    use_spectral = method in ("spectral_svd", "consensus_spectral")
    use_consensus = method == "consensus_spectral"
    spectral_ops = _compile_spectral_ops(layers, device, use_spectral)

    K = X_slices_cpu.shape[1]
    if K == 1:
        res = _probe_subspace(
            layers, X_slices_cpu[:, 0, :], device,
            method=method, spectral_ops=spectral_ops, chunk_size=chunk_size
        )
        if res is not None:
            res["whiteners"] = [res["whitener"]]
            res["method"] = method
        return res

    z_list, raw_list, lift_list, agree_list, base_list, whiteners = [], [], [], [], [], []
    for k in range(K):
        res_k = _probe_subspace(
            layers, X_slices_cpu[:, k, :], device,
            method=method, spectral_ops=spectral_ops, chunk_size=chunk_size
        )
        if res_k is None:
            whiteners.append(None)
            continue
        z_list.append(res_k["z_scores"])
        raw_list.append(res_k["raw_scores"])
        lift_list.append(res_k["lifts"])
        agree_list.append(res_k["agree_pct"])
        base_list.append(res_k["baseline_raw"])
        whiteners.append(res_k["whitener"])

    if not z_list:
        return None

    z_mat = torch.stack(z_list, dim=0)
    if use_consensus and z_mat.shape[0] >= 4:
        z_sorted, _ = torch.sort(z_mat, dim=0)
        z_trim = z_sorted[1:-1].mean(dim=0)
        z_med = torch.median(z_mat, dim=0).values
        z_comb = 0.5 * z_trim + 0.5 * z_med
    else:
        z_comb = z_mat.mean(dim=0)

    final_z = (z_comb - z_comb.mean()) / z_comb.std().clamp_min(1e-8)
    raw_mean = sum(raw_list) / len(raw_list)
    lift_mean = sum(lift_list) / len(lift_list)
    agree_mean = sum(agree_list) / len(agree_list)
    baseline_mean = sum(base_list) / len(base_list)
    raw_std = float(raw_mean.std().item())
    selectivity_cv = 100.0 * raw_std / max(baseline_mean, 1e-8)

    return {
        "z_scores": final_z,
        "raw_scores": raw_mean,
        "lifts": lift_mean,
        "agree_pct": agree_mean,
        "baseline_raw": baseline_mean,
        "raw_std": raw_std,
        "selectivity_cv": selectivity_cv,
        "whiteners": whiteners,
        "spectral_ops": spectral_ops,
        "method": method,
    }


def _probe_single_slices(layers, vec_slices_cpu, probe_out, device):
    """Evaluate a [1, K, d] prompt or candidate vector using the exact same whitener & spectral operator."""
    if not layers or vec_slices_cpu is None or probe_out is None:
        return None, None

    K = vec_slices_cpu.shape[1]
    whiteners = probe_out.get("whiteners") or [None] * K
    spectral_ops = probe_out.get("spectral_ops") or [None] * len(layers)
    slice_raws = []

    b_indices = [l["block_idx"] for l in layers if l.get("block_idx") is not None]
    min_block = min(b_indices) if b_indices else None

    with torch.no_grad():
        for k in range(K):
            x_cpu = vec_slices_cpu[:, k, :]
            if k < len(whiteners) and whiteners[k] is not None:
                x_cpu = _apply_soft_zca_whitener(x_cpu, whiteners[k])
            x = x_cpu.to(device=device, dtype=torch.float32)
            xn = torch.linalg.norm(x, dim=-1).clamp_min(1e-8)

            total_w = 0.0
            raw_sum = 0.0
            for layer, spec_op_cpu in zip(layers, spectral_ops):
                w = _layer_effective_weight(layer, min_block)
                spec_op_dev = spec_op_cpu.to(device=device, dtype=torch.float32) if spec_op_cpu is not None else None
                rg = _score_layer_gain(layer, x, xn, spectral_op_dev=spec_op_dev)
                raw_sum += float(rg[0].item()) * w
                total_w += w
            if total_w > 0:
                slice_raws.append(raw_sum / total_w)

    if not slice_raws:
        return None, None

    prompt_raw = sum(slice_raws) / len(slice_raws)
    lift = prompt_raw / max(probe_out["baseline_raw"], 1e-8)
    ref_mean = float(probe_out["raw_scores"].mean().item())
    ref_std = max(float(probe_out["raw_scores"].std().item()), 1e-8)
    z_val = (prompt_raw - ref_mean) / ref_std
    return lift, z_val


def _scan_direct_token_embeddings(embed_layers, tokenizers, top_k):
    """Exact row-norm scan for LoRAs that directly patch token embedding tables."""
    results = []
    for layer in embed_layers:
        out_dim, in_dim = layer["out_dim"], layer["in_dim"]
        if layer["diff"] is not None:
            W = layer["diff"].float()
            row_norms = torch.linalg.norm(W, dim=1) if out_dim >= in_dim else torch.linalg.norm(W, dim=0)
        else:
            B = layer["up"].float() * float(layer["scale"])
            A = layer["down"].float()
            if out_dim >= in_dim:
                G_A = A @ A.t()
                row_norms = torch.sqrt(torch.sum((B @ G_A) * B, dim=-1).clamp_min(0.0))
            else:
                G_B = B.t() @ B
                At = A.t()
                row_norms = torch.sqrt(torch.sum((At @ G_B) * At, dim=-1).clamp_min(0.0))

        vsize = row_norms.shape[0]
        matched_tok = None
        for tname, tinfo in tokenizers.items():
            if abs(tinfo["vocab_size"] - vsize) <= 512:
                matched_tok = (tname, tinfo)
                break

        mean_n = float(row_norms.mean().item())
        std_n = max(float(row_norms.std().item()), 1e-8)
        k = min(top_k, vsize)
        vals, idxs = torch.topk(row_norms, k=k)
        hf_tok = matched_tok[1]["hf_tok"] if matched_tok else None
        inv_vocab = None
        if hf_tok is not None and hasattr(hf_tok, "get_vocab"):
            try:
                inv_vocab = {v: k for k, v in hf_tok.get_vocab().items()}
            except Exception:
                pass

        items = []
        for val, idx in zip(vals.tolist(), idxs.tolist()):
            tok_str = _decode_token_id(hf_tok, idx, inv_vocab) if hf_tok else f"<id:{idx}>"
            z = (val - mean_n) / std_n
            items.append({"token": tok_str, "id": int(idx), "norm": val, "z": z})

        results.append({
            "layer": layer["key"],
            "tokenizer": matched_tok[0] if matched_tok else "unknown",
            "items": items,
        })
    return results


# ---------------------------------------------------------------------------
# Noise Guard & Conflict-Free Prompt Synthesis
# ---------------------------------------------------------------------------

def _evaluate_noise_guard(
    guard_mode,
    contextual_meta,
    contextual_ranked,
    active_ctx_layers,
    static_winners,
):
    """
    Determine whether the weight signal is clean enough for specific prompt synthesis
    or should safely fall back to coarse domain names only (e.g., 'appearance').
    Returns (domain_only: bool, reasons: list[str]).
    """
    if guard_mode == "off":
        return False, []

    has_strong_static = any(item["z"] >= 3.0 and _is_clean_word(item["token"]) for item in static_winners)
    if has_strong_static:
        return False, []

    reasons = []
    has_direct_text = any(
        l["role"] in ("token_embed", "text_encoder_early", "cross_attn_text", "dit_text_input")
        for l in active_ctx_layers
    )

    if contextual_meta.get("deep_fallback", False):
        min_b = contextual_meta.get("probed_min_block")
        if min_b is not None and min_b >= 15:
            reasons.append(f"very deep start block (min_block={min_b}): static text probing is near noise floor")
        elif min_b is not None:
            reasons.append(f"deep diffusion blocks only (from block {min_b}, basis gap across skipped layers)")
        else:
            reasons.append("deep diffusion blocks only (basis gap across skipped layers)")

    if guard_mode == "strict" and not has_direct_text:
        if not reasons:
            reasons.append("no direct text-entry layers in LoRA (strict guard)")

    if contextual_ranked:
        top1_lift = contextual_ranked[0]["lift"]
        cv = contextual_meta.get("selectivity_cv", 0.0)
        if cv < 10.0 and top1_lift < 1.25:
            reasons.append(f"flat text selectivity (CV={cv:.1f}%, peak Lift={top1_lift:.2f}x)")

        if contextual_meta.get("probed_layers", 0) >= 4:
            top5 = contextual_ranked[:5]
            mean_agree = sum(x.get("agree", 100.0) for x in top5) / max(1, len(top5))
            if mean_agree < 52.0:
                reasons.append(f"low cross-layer consensus (top-5 agree={mean_agree:.0f}%)")

    return bool(reasons), reasons


def _synthesize_domain_only_output(prompt_source, meta_info, category_stats):
    """Return clean coarse domain name(s) (e.g., 'appearance') without hallucinated specifics."""
    triggers = []
    if prompt_source == "weights_and_metadata":
        triggers.extend(meta_info.get("trigger_phrases", [])[:2])

    domains = []
    if category_stats:
        top1 = category_stats[0]
        if top1["domain_score"] >= 0.25:
            domains.append(top1["category"])
            if len(category_stats) >= 2:
                top2 = category_stats[1]
                if top2["domain_score"] >= 0.50 and top2["domain_score"] >= 0.85 * top1["domain_score"]:
                    domains.append(top2["category"])

    if not domains:
        domains = ["generic"]

    if triggers:
        return ", ".join(triggers + domains)
    return ", ".join(domains)


def _dedup_and_resolve_conflicts(ranked_items, max_items):
    """
    Keep highest-scoring items while dropping duplicates, substring redundancies,
    and mutually exclusive contradictions (e.g. 'long hair' vs 'short hair').
    """
    selected = []
    seen_lower = set()
    used_groups = set()

    for item in ranked_items:
        phrase = re.sub(r"\s+", " ", str(item["concept"]).strip())
        if not phrase:
            continue
        low = phrase.lower()
        if low in seen_lower:
            continue

        conflict = False
        matched_groups = []
        for gname, members in CONFLICT_GROUPS.items():
            if low in members:
                if gname in used_groups:
                    conflict = True
                    break
                matched_groups.append(gname)
        if conflict:
            continue

        if any(re.search(rf"\b{re.escape(low)}\b", s["concept"].lower()) for s in selected):
            continue

        selected.append({**item, "concept": phrase})
        seen_lower.add(low)
        used_groups.update(matched_groups)

        if len(selected) >= max_items:
            break

    return selected


def _synthesize_activating_prompt(
    prompt_style,
    prompt_source,
    arch_hint,
    top_k,
    meta_info,
    static_winners,
    contextual_ranked,
):
    """Build a coherent, non-contradictory prompt strictly from the top_k highest-activating signals."""
    if prompt_style == "auto":
        eff_style = "tags" if any(x in arch_hint.lower() for x in ("sd1.5", "sdxl", "clip-only")) else "natural"
    else:
        eff_style = prompt_style

    triggers = []
    if prompt_source == "weights_and_metadata":
        triggers.extend(meta_info.get("trigger_phrases", [])[:2])
        if not triggers and meta_info.get("top_tags"):
            top_tag = meta_info["top_tags"][0][0]
            if len(top_tag) <= 32:
                triggers.append(top_tag)

    for item in static_winners:
        if item["z"] >= 3.0 and _is_clean_word(item["token"]):
            tok = item["token"].strip()
            if tok.lower() not in {t.lower() for t in triggers}:
                triggers.append(tok)
            if len(triggers) >= 3:
                break

    if not triggers and not contextual_ranked:
        return "", eff_style

    pool = contextual_ranked[:max(1, int(top_k))]
    strong = [item for item in pool if item["lift"] > 1.0 and item["z"] >= 1.0]
    if len(strong) < min(3, len(pool)):
        strong = [item for item in pool if item["lift"] > 1.0][:min(4, len(pool))]

    max_concepts = max(1, int(top_k) - len(triggers)) if eff_style == "tags" else min(max(3, int(top_k)), 14)
    chosen = _dedup_and_resolve_conflicts(strong, max_items=max_concepts)

    if not triggers and not chosen:
        return "", eff_style

    if eff_style == "tags":
        tag_list = list(triggers) + [x["concept"] for x in chosen]
        deduped = []
        seen = set()
        for t in tag_list:
            low = t.lower()
            if low not in seen:
                seen.add(low)
                deduped.append(t)
        return ", ".join(deduped[:int(top_k)]), eff_style

    by_cat = collections.defaultdict(list)
    for item in chosen:
        by_cat[item["category"]].append(item["concept"])

    clause_cap = 1 if top_k <= 6 else (2 if top_k <= 15 else 3)
    style = by_cat["style"][:min(2, clause_cap)]
    framing = by_cat["framing_pose"][:min(2, clause_cap)]
    subj = by_cat["subject"][:min(2, clause_cap)]
    app = by_cat["appearance"][:clause_cap + 1]
    cloth = by_cat["clothing"][:min(2, clause_cap)]
    setting = by_cat["setting"][:1 if top_k <= 12 else 2]
    light = by_cat["lighting_camera"][:clause_cap]
    mood = by_cat["mood_color"][:min(2, clause_cap)]

    parts = []
    lead_style = ", ".join(style)
    lead_framing = ", ".join(framing)
    lead_subj = ", ".join(subj)

    opening_bits = []
    if triggers:
        opening_bits.append(", ".join(triggers))

    if lead_style and lead_framing and lead_subj:
        opening_bits.append(f"{lead_style}, {lead_framing} of {lead_subj}")
    elif lead_style and lead_subj:
        opening_bits.append(f"{lead_style} of {lead_subj}")
    elif lead_framing and lead_subj:
        opening_bits.append(f"{lead_framing} of {lead_subj}")
    elif lead_style and lead_framing:
        opening_bits.append(f"{lead_style}, {lead_framing}")
    elif lead_subj:
        opening_bits.append(lead_subj)
    elif lead_style:
        opening_bits.append(lead_style)
    elif lead_framing:
        opening_bits.append(lead_framing)

    if opening_bits:
        parts.append(", ".join(opening_bits))
    if app:
        parts.append(f"with {', '.join(app)}")
    if cloth:
        parts.append(f"wearing {', '.join(cloth)}")
    if setting:
        parts.append(f"in {', '.join(setting)}")
    if light:
        parts.append(", ".join(light))
    if mood:
        parts.append(", ".join(mood))

    prompt = ", ".join(parts).strip()
    if prompt:
        prompt = prompt[0].upper() + prompt[1:]
        if not prompt.endswith("."):
            prompt += "."
    return prompt, eff_style


# ---------------------------------------------------------------------------
# ComfyUI Node
# ---------------------------------------------------------------------------

class LoRA_Token_Probe:
    @classmethod
    def INPUT_TYPES(cls):
        loras = ["None"] + folder_paths.get_filename_list("loras")
        return {
            "required": {
                "lora_name": (loras, {"default": "None"}),
                "probe_mode": (
                    [
                        "fast (core visual concepts + static vocab)",
                        "deep (extended visual concepts + static vocab)",
                        "metadata_only",
                    ],
                    {"default": "fast (core visual concepts + static vocab)"},
                ),
                "scoring_method": (
                    list(SCORING_METHODS.keys()),
                    {"default": "consensus_spectral (balanced, anti-outlier)"},
                ),
                "noise_guard": (
                    list(NOISE_GUARD_MODES.keys()),
                    {"default": "auto (domain-only on high noise)"},
                ),
                "prompt_style": (["auto", "natural", "tags"], {"default": "auto"}),
                "prompt_source": (["weights_only", "weights_and_metadata"], {"default": "weights_only"}),
                "top_k": ("INT", {"default": 15, "min": 3, "max": 60, "step": 1}),
                "use_disk_cache": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "clip": ("CLIP",),
                "model": ("MODEL",),
                "lora": ("LORA_MODEL",),
                "custom_probe_words": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "placeholder": "Optional comma-separated candidates to test (e.g. ohwx, sks woman, watercolor)",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("suggested_prompt", "log")
    FUNCTION = "probe_lora"
    OUTPUT_NODE = True
    CATEGORY = "advanced/loaders/Trolljump"

    def _detect_architecture_hint(self, layers, tokenizers, cond_dim):
        keys_joined = " ".join(l["key"].lower() for l in layers[:120])
        tok_names = " ".join(tokenizers.keys()).lower()
        if "txtfusion" in keys_joined or "qwen3vl" in tok_names:
            return "DiT (Krea 2)"
        if "cap_embedder" in keys_joined or "context_refiner" in keys_joined or "qwen" in tok_names:
            return "DiT (ZIT / Lumina2 / Qwen)"
        if "double_blocks" in keys_joined or "single_blocks" in keys_joined or "flux" in tok_names:
            return "DiT (FLUX)"
        if "joint_blocks" in keys_joined:
            return "DiT (SD3)"
        if "attn2" in keys_joined or "down_blocks" in keys_joined or "input_blocks" in keys_joined:
            if cond_dim == 2048 or "clip_g" in tok_names:
                return "UNet (SDXL / CLIP-only)"
            return "UNet (SD1.5 / CLIP-only)"
        if "t5" in tok_names or "gemma" in tok_names or "llama" in tok_names:
            return "DiT (LLM-backed)"
        return "Generic LoRA"

    def _select_best_layers_for_dim(self, layers, dim, exclude_te=True):
        """Pick residual-stream input layers matching dim, excluding non_residual output projections."""
        excluded_roles = {"non_residual"}
        if exclude_te:
            excluded_roles |= {"token_embed", "text_encoder_early", "text_encoder_deep"}

        matching = [l for l in layers if l["in_dim"] == dim and l["role"] not in excluded_roles]
        if not matching:
            return [], False

        for tier in (
            {"cross_attn_text", "dit_text_input"},
            {"dit_text_secondary", "dit_block0"},
            {"dit_joint_early"},
        ):
            tier_layers = [l for l in matching if l["role"] in tier]
            if tier_layers:
                return tier_layers, False

        # Deep fallback: focus on the earliest available block window (handles pruned start/middle/end)
        numbered = [l for l in matching if l.get("block_idx") is not None]
        if numbered:
            min_b = min(l["block_idx"] for l in numbered)
            window = [l for l in numbered if l["block_idx"] <= min_b + 4]
            if window:
                return window, True

        return matching, True

    def _load_lora_layers(self, lora_name, probe_mode, clip, model, lora):
        """Load LoRA weights & safetensors metadata from highest-priority source."""
        layers = []
        skipped_layers = 0
        source_label = "None"
        raw_meta = {}

        if lora is not None and isinstance(lora, dict) and len(lora) > 0:
            layers, skipped_layers = _parse_raw_lora_dict(lora)
            source_label = "LORA_MODEL (in-memory)"
            if lora_name and lora_name != "None":
                lp = folder_paths.get_full_path("loras", lora_name)
                if lp:
                    raw_meta = _read_safetensors_metadata(lp)
        elif lora_name and lora_name != "None":
            lora_path = folder_paths.get_full_path("loras", lora_name)
            if lora_path is None:
                return None, 0, lora_name, {}, f"LoRA file '{lora_name}' not found."
            raw_meta = _read_safetensors_metadata(lora_path)
            source_label = lora_name
            if probe_mode != "metadata_only":
                lora_sd = comfy.utils.load_torch_file(lora_path, safe_load=True)
                layers, skipped_layers = _parse_raw_lora_dict(lora_sd)
        else:
            src_parts = []
            if model is not None:
                m_layers, m_skip = _extract_layers_from_patcher(model)
                layers.extend(m_layers)
                skipped_layers += m_skip
                if m_layers:
                    src_parts.append(f"MODEL.patches ({len(m_layers)})")
            if clip is not None and hasattr(clip, "patcher"):
                c_layers, c_skip = _extract_layers_from_patcher(clip.patcher, prefix_hint="text_encoder")
                layers.extend(c_layers)
                skipped_layers += c_skip
                if c_layers:
                    src_parts.append(f"CLIP.patches ({len(c_layers)})")
            source_label = " + ".join(src_parts) if src_parts else "No LoRA source connected"

        return layers, skipped_layers, source_label, raw_meta, None

    def _run_stage1_static_vocab(self, layers, tokenizers, embeddings, compute_device, method, top_k, diagnostics):
        """Run Stage 1A (direct token_embedding patches) and Stage 1B (full-vocab TE scan)."""
        direct_embed_results = []
        static_vocab_results = []
        static_winners_flat = []

        embed_layers = [l for l in layers if l["role"] == "token_embed"]
        if embed_layers:
            direct_embed_results = _scan_direct_token_embeddings(embed_layers, tokenizers, top_k)
            for res in direct_embed_results:
                static_winners_flat.extend(res["items"][:5])

        # Stage 1B scans 50k-150k vocab rows; skip N*D ZCA SVD on 150k rows
        te_method = "consensus_spectral" if method == "whitened_zca" else method
        te_layers = [l for l in layers if l["role"] in ("text_encoder_early", "text_encoder_deep")]
        if te_layers and embeddings:
            for emb_info in embeddings:
                matched_te = [l for l in te_layers if l["in_dim"] == emb_info["dim"]]
                if not matched_te:
                    continue
                early_te = [l for l in matched_te if l["role"] == "text_encoder_early"]
                active_te = early_te if early_te else matched_te

                try:
                    emb_weight = emb_info["module"].weight.detach()
                    if emb_weight.device.type == "meta":
                        continue
                    E_cpu = emb_weight.float().cpu()
                except Exception as e:
                    diagnostics.append(f"Could not read embedding table '{emb_info['name']}': {e}")
                    continue

                probe_out = _probe_subspace(active_te, E_cpu, compute_device, method=te_method, chunk_size=8192)
                if probe_out is None:
                    continue

                matched_tok = _match_tokenizer_to_embedding(emb_info, tokenizers)
                hf_tok = matched_tok[1]["hf_tok"] if matched_tok else None
                tname = matched_tok[0] if matched_tok else emb_info["name"]
                inv_vocab = None
                if hf_tok is not None and hasattr(hf_tok, "get_vocab"):
                    try:
                        inv_vocab = {v: k for k, v in hf_tok.get_vocab().items()}
                    except Exception:
                        pass

                z_scores = probe_out["z_scores"]
                lifts = probe_out["lifts"]
                raw_scores = probe_out["raw_scores"]
                agree_pct = probe_out["agree_pct"]

                scan_k = min(max(top_k * 10, 300), z_scores.shape[0])
                top_vals, top_idxs = torch.topk(z_scores, k=scan_k)

                raw_top = []
                clean_top = []
                seen_clean = set()
                for z_val, tid in zip(top_vals.tolist(), top_idxs.tolist()):
                    tok_str = _decode_token_id(hf_tok, tid, inv_vocab) if hf_tok else f"<id:{tid}>"
                    entry = {
                        "token": tok_str,
                        "id": int(tid),
                        "z": float(z_val),
                        "lift": float(lifts[tid].item()),
                        "agree": float(agree_pct[tid].item()),
                        "raw": float(raw_scores[tid].item()),
                    }
                    if len(raw_top) < min(12, top_k):
                        raw_top.append(entry)
                    if _is_clean_word(tok_str):
                        low = tok_str.strip().lower()
                        if low not in seen_clean:
                            seen_clean.add(low)
                            clean_top.append(entry)
                            if len(clean_top) >= top_k:
                                break

                static_vocab_results.append({
                    "encoder": tname,
                    "emb_name": emb_info["name"],
                    "vocab_size": E_cpu.shape[0],
                    "layers_used": len(active_te),
                    "early_only": bool(early_te),
                    "selectivity_cv": probe_out["selectivity_cv"],
                    "raw_top": raw_top,
                    "clean_top": clean_top,
                })
                static_winners_flat.extend(clean_top[:5])

        return direct_embed_results, static_vocab_results, static_winners_flat

    def probe_lora(
        self,
        lora_name,
        probe_mode,
        scoring_method,
        noise_guard,
        prompt_style,
        prompt_source,
        top_k,
        use_disk_cache,
        clip=None,
        model=None,
        lora=None,
        custom_probe_words="",
    ):
        t0 = time.perf_counter()
        diagnostics = []
        method_key = SCORING_METHODS.get(scoring_method, "consensus_spectral")
        guard_key = NOISE_GUARD_MODES.get(noise_guard, "auto")

        layers, skipped_layers, source_label, raw_meta, load_err = self._load_lora_layers(
            lora_name, probe_mode, clip, model, lora
        )
        if load_err is not None:
            msg = f"[Trolljump LoRA Token Probe] Error: {load_err}"
            _safe_console_print(msg)
            return ("", msg)

        meta_info = _extract_metadata_summary(raw_meta)

        if not layers and probe_mode != "metadata_only":
            log_text = "\n".join([
                "=== Trolljump LoRA Token Probe (v5) ===",
                f"Source: {source_label}",
                "",
                "No active 2D/1x1 LoRA weights found. Connect LORA_MODEL, pick a lora_name,",
                "or connect a MODEL/CLIP with applied LoRA patches.",
            ])
            _safe_console_print(log_text)
            return ("", log_text)

        role_counts = collections.Counter(l["role"] for l in layers)
        diff_count = sum(1 for l in layers if l["diff"] is not None)
        lowrank_count = len(layers) - diff_count
        lora_block_coverage, _ = _summarize_block_coverage(layers)

        tokenizers, embeddings = _discover_clip_components(clip)
        compute_device = comfy.model_management.get_torch_device()

        # Stage 1: Direct Embeddings & Full-Vocab TE Scan
        direct_embed_results, static_vocab_results, static_winners_flat = [], [], []
        if probe_mode != "metadata_only" and clip is not None:
            direct_embed_results, static_vocab_results, static_winners_flat = self._run_stage1_static_vocab(
                layers, tokenizers, embeddings, compute_device, method_key, top_k, diagnostics
            )

        # Stage 2: Contextual Visual Concept Probe
        contextual_ranked = []
        category_stats = []
        custom_ranked = []
        contextual_meta = {
            "status": "skipped",
            "cache_hit": False,
            "projector": None,
            "probed_layers": 0,
            "probed_keys": [],
            "probed_min_block": None,
            "block_coverage": lora_block_coverage,
            "deep_fallback": False,
            "baseline_raw": 0.0,
            "raw_std": 0.0,
            "selectivity_cv": 0.0,
            "cond_dim": 0,
            "bank_size": 0,
            "sample_span": None,
        }
        active_ctx_layers = []
        ctx_probe_out = None
        probe_bank = None
        active_split_k = 1
        active_proj_mod = None
        used_pooled_branch = False

        if probe_mode != "metadata_only" and clip is not None:
            try:
                probe_bank = _build_or_load_probe_bank(clip, tokenizers, probe_mode, use_disk_cache)
                contextual_meta["cache_hit"] = probe_bank["cache_hit"]
                contextual_meta["cond_dim"] = probe_bank["cond_dim"]
                contextual_meta["bank_size"] = len(probe_bank["concepts"])
                contextual_meta["sample_span"] = probe_bank["sample_span"]

                cond_mat = probe_bank["cond"]
                pooled_mat = probe_bank["pooled"]
                cond_dim = probe_bank["cond_dim"]

                non_te_dims = {
                    l["in_dim"] for l in layers
                    if l["role"] not in ("non_residual", "token_embed", "text_encoder_early", "text_encoder_deep")
                }

                X_slices = None
                proj_debug = []

                # 2A: Direct match (SD1.5/SDXL attn2, direct txt_in/cap_embedder LoRAs)
                active_ctx_layers, deep_fb = self._select_best_layers_for_dim(layers, cond_dim, exclude_te=True)
                if active_ctx_layers:
                    X_slices, _ = _prepare_probe_slices(cond_mat, 1, None, compute_device)
                    contextual_meta["deep_fallback"] = deep_fb

                # 2B: Multi-layer concatenated LLM hidden states ONLY when d matches
                # the actual LLM embedding dim AND hits direct text-entry layers (e.g. Krea2 txtfusion).
                if X_slices is None:
                    llm_emb_dims = {e["dim"] for e in embeddings}
                    div_candidates = []
                    for d in sorted(non_te_dims, reverse=True):
                        if llm_emb_dims and d not in llm_emb_dims:
                            continue
                        if d >= 512 and cond_dim > d and cond_dim % d == 0:
                            k_split = cond_dim // d
                            if 2 <= k_split <= 32:
                                cand_layers, cand_deep_fb = self._select_best_layers_for_dim(layers, d, exclude_te=True)
                                if cand_layers and not cand_deep_fb and any(
                                    l["role"] in ("dit_text_input", "cross_attn_text") for l in cand_layers
                                ):
                                    div_candidates.append((0, -d, k_split, cand_layers, cand_deep_fb))
                    if div_candidates:
                        div_candidates.sort()
                        _, _, k_split, cand_layers, cand_deep_fb = div_candidates[0]
                        X_slices, _ = _prepare_probe_slices(cond_mat, k_split, None, compute_device)
                        active_ctx_layers = cand_layers
                        active_split_k = k_split
                        contextual_meta["projector"] = f"multi-layer split {cond_dim} -> {k_split}x{cond_dim // k_split}"
                        contextual_meta["deep_fallback"] = cand_deep_fb

                # 2C: Route through base model's text projector (ZIT cap_embedder, FLUX txt_in, Krea 2 txtmlp/projector)
                if X_slices is None:
                    proj_slices, proj_path, split_k, proj_mod, proj_debug = _find_and_project_via_model(
                        model, cond_mat, non_te_dims, compute_device
                    )
                    if proj_slices is not None:
                        active_ctx_layers, deep_fb = self._select_best_layers_for_dim(layers, proj_slices.shape[2], exclude_te=True)
                        if active_ctx_layers:
                            X_slices = proj_slices
                            active_split_k = split_k
                            active_proj_mod = proj_mod
                            if split_k > 1:
                                contextual_meta["projector"] = (
                                    f"split {cond_dim}->{split_k}x{cond_dim // split_k} + {proj_path} -> {proj_slices.shape[2]}"
                                )
                            else:
                                contextual_meta["projector"] = f"{proj_path} -> {proj_slices.shape[2]}"
                            contextual_meta["deep_fallback"] = deep_fb

                # 2D: Pooled CLIP output (vector_in / y_embedder)
                if X_slices is None and pooled_mat is not None:
                    active_ctx_layers, deep_fb = self._select_best_layers_for_dim(layers, pooled_mat.shape[1], exclude_te=True)
                    if active_ctx_layers:
                        X_slices, _ = _prepare_probe_slices(pooled_mat, 1, None, compute_device)
                        used_pooled_branch = True
                        contextual_meta["projector"] = "pooled_output"
                        contextual_meta["deep_fallback"] = deep_fb

                # 2E: Fallback if LoRA only modifies Text Encoder layers matching cond_dim
                if X_slices is None:
                    te_match = [l for l in layers if l["in_dim"] == cond_dim and l["role"] != "non_residual"]
                    if te_match:
                        active_ctx_layers = te_match
                        X_slices, _ = _prepare_probe_slices(cond_mat, 1, None, compute_device)
                        contextual_meta["projector"] = "text_encoder_direct"

                if X_slices is not None and active_ctx_layers:
                    ctx_probe_out = _probe_subspace_multislice(
                        active_ctx_layers, X_slices, compute_device, method=method_key
                    )
                    if ctx_probe_out is not None:
                        contextual_meta["status"] = "ok"
                        contextual_meta["probed_layers"] = len(active_ctx_layers)
                        contextual_meta["probed_keys"] = [l["key"] for l in active_ctx_layers[:4]]
                        _, probed_min_b = _summarize_block_coverage(active_ctx_layers)
                        contextual_meta["probed_min_block"] = probed_min_b
                        contextual_meta["baseline_raw"] = ctx_probe_out["baseline_raw"]
                        contextual_meta["raw_std"] = ctx_probe_out["raw_std"]
                        contextual_meta["selectivity_cv"] = ctx_probe_out["selectivity_cv"]

                        z_scores = ctx_probe_out["z_scores"]
                        lifts = ctx_probe_out["lifts"]
                        raw_scores = ctx_probe_out["raw_scores"]
                        agree_pct = ctx_probe_out["agree_pct"]

                        order = torch.argsort(z_scores, descending=True).tolist()
                        for idx in order:
                            contextual_ranked.append({
                                "concept": probe_bank["concepts"][idx],
                                "category": probe_bank["categories"][idx],
                                "z": float(z_scores[idx].item()),
                                "lift": float(lifts[idx].item()),
                                "agree": float(agree_pct[idx].item()),
                                "raw": float(raw_scores[idx].item()),
                            })

                        cat_buckets = collections.defaultdict(list)
                        for item in contextual_ranked:
                            cat_buckets[item["category"]].append(item)
                        for cat, items in cat_buckets.items():
                            top_n = max(5, min(12, len(items) // 5))
                            top_slice = items[:top_n]
                            domain_score = sum(x["z"] for x in top_slice) / max(1, len(top_slice))
                            category_stats.append({
                                "category": cat,
                                "domain_score": domain_score,
                                "top_n": len(top_slice),
                                "examples": [x["concept"] for x in items[:3]],
                            })
                        category_stats.sort(key=lambda x: x["domain_score"], reverse=True)

                        if contextual_meta["deep_fallback"]:
                            diagnostics.append(
                                "Only deep diffusion blocks matched (no early text-stream layers in this LoRA). "
                                "Static probing across skipped transformer blocks only resolves coarse domain reliably."
                            )

                        custom_list = [w.strip() for w in re.split(r"[,\n;]+", custom_probe_words or "") if w.strip()]
                        if custom_list:
                            for cand in custom_list:
                                try:
                                    c, p, toks = _encode_clip_single(clip, cand)
                                    if used_pooled_branch and isinstance(p, torch.Tensor):
                                        vec_2d = p.reshape(1, -1).float().cpu()
                                    else:
                                        vec_1d, _ = _extract_concept_vector(
                                            c, toks, probe_bank["empty_ids"], empty_seq=probe_bank["empty_seq"]
                                        )
                                        vec_2d = vec_1d.unsqueeze(0)
                                    c_slices, _ = _prepare_probe_slices(vec_2d, active_split_k, active_proj_mod, compute_device)
                                    if c_slices is not None:
                                        c_lift, c_z = _probe_single_slices(active_ctx_layers, c_slices, ctx_probe_out, compute_device)
                                        if c_lift is not None:
                                            custom_ranked.append({"candidate": cand, "z": c_z, "lift": c_lift})
                                except Exception:
                                    pass
                            custom_ranked.sort(key=lambda x: x["z"], reverse=True)
                else:
                    contextual_meta["status"] = "dim_mismatch"
                    diagnostics.append(
                        f"Dimension mismatch: CLIP output dim={cond_dim}, while LoRA residual layers "
                        f"expect in_dim in {sorted(non_te_dims)[:6]}."
                    )
                    if model is None:
                        diagnostics.append(
                            "MODEL pin is not connected. Connect the base MODEL so the node can route embeddings "
                            "through the model's text projector (cap_embedder / txt_in / txtmlp)."
                        )
                    else:
                        diagnostics.extend(proj_debug)
            except Exception as e:
                contextual_meta["status"] = "error"
                diagnostics.append(f"Contextual probe error: {e}")
        elif clip is None and probe_mode != "metadata_only":
            diagnostics.append("CLIP pin is not connected. Connect CLIP for weight probing (only metadata checked).")

        # Stage 3: Noise Guard check & Output synthesis
        arch_hint = self._detect_architecture_hint(layers, tokenizers, contextual_meta["cond_dim"])
        domain_only, guard_reasons = _evaluate_noise_guard(
            guard_mode=guard_key,
            contextual_meta=contextual_meta,
            contextual_ranked=contextual_ranked,
            active_ctx_layers=active_ctx_layers,
            static_winners=static_winners_flat,
        )

        if domain_only:
            suggested_prompt = _synthesize_domain_only_output(prompt_source, meta_info, category_stats)
            eff_style = "domain_only"
            verify_lift, verify_z = None, None
        else:
            suggested_prompt, eff_style = _synthesize_activating_prompt(
                prompt_style=prompt_style,
                prompt_source=prompt_source,
                arch_hint=arch_hint,
                top_k=top_k,
                meta_info=meta_info,
                static_winners=static_winners_flat,
                contextual_ranked=contextual_ranked,
            )
            verify_lift, verify_z = None, None
            if (
                clip is not None
                and active_ctx_layers
                and ctx_probe_out is not None
                and probe_bank is not None
                and suggested_prompt
            ):
                try:
                    c, p, toks = _encode_clip_single(clip, suggested_prompt)
                    if used_pooled_branch and isinstance(p, torch.Tensor):
                        p_vec_2d = p.reshape(1, -1).float().cpu()
                    else:
                        p_vec_1d, _ = _extract_concept_vector(
                            c, toks, probe_bank["empty_ids"], empty_seq=probe_bank["empty_seq"]
                        )
                        p_vec_2d = p_vec_1d.unsqueeze(0)
                    p_slices, _ = _prepare_probe_slices(p_vec_2d, active_split_k, active_proj_mod, compute_device)
                    if p_slices is not None:
                        verify_lift, verify_z = _probe_single_slices(active_ctx_layers, p_slices, ctx_probe_out, compute_device)
                except Exception:
                    pass

        elapsed = time.perf_counter() - t0
        log_text = self._format_report(
            source_label=source_label,
            probe_mode=probe_mode,
            scoring_method=method_key,
            noise_guard=guard_key,
            domain_only=domain_only,
            guard_reasons=guard_reasons,
            prompt_style=eff_style,
            prompt_source=prompt_source,
            top_k=top_k,
            arch_hint=arch_hint,
            layers=layers,
            lowrank_count=lowrank_count,
            diff_count=diff_count,
            skipped_layers=skipped_layers,
            role_counts=role_counts,
            tokenizers=tokenizers,
            meta_info=meta_info,
            direct_embed_results=direct_embed_results,
            static_vocab_results=static_vocab_results,
            contextual_meta=contextual_meta,
            contextual_ranked=contextual_ranked,
            category_stats=category_stats,
            custom_ranked=custom_ranked,
            suggested_prompt=suggested_prompt,
            verify_lift=verify_lift,
            verify_z=verify_z,
            diagnostics=diagnostics,
            elapsed=elapsed,
        )

        _safe_console_print("\n" + log_text + "\n")
        return (suggested_prompt, log_text)

    def _format_report(
        self,
        source_label,
        probe_mode,
        scoring_method,
        noise_guard,
        domain_only,
        guard_reasons,
        prompt_style,
        prompt_source,
        top_k,
        arch_hint,
        layers,
        lowrank_count,
        diff_count,
        skipped_layers,
        role_counts,
        tokenizers,
        meta_info,
        direct_embed_results,
        static_vocab_results,
        contextual_meta,
        contextual_ranked,
        category_stats,
        custom_ranked,
        suggested_prompt,
        verify_lift,
        verify_z,
        diagnostics,
        elapsed,
    ):
        lines = []
        lines.append("=== Trolljump LoRA Token Probe (v5) ===")
        lines.append(f"Source:        {source_label}")
        if probe_mode != "metadata_only":
            lines.append(f"Layers:        {len(layers)} active ({lowrank_count} low-rank, {diff_count} diff) | Skipped: {skipped_layers}")
        lines.append(f"Detected Arch: {arch_hint}")
        if tokenizers:
            tok_summary = ", ".join(f"{k}(v={v['vocab_size']})" for k, v in tokenizers.items())
            lines.append(f"CLIP Encoders: {tok_summary} | cond_dim={contextual_meta['cond_dim']}")
        else:
            lines.append("CLIP Encoders: (not connected)")

        cache_str = "HIT" if contextual_meta["cache_hit"] else "BUILT"
        if contextual_meta["status"] == "skipped":
            cache_str = "N/A"
        lines.append(
            f"Scoring:       {scoring_method} | Noise Guard: {noise_guard} | "
            f"Bank: {contextual_meta['bank_size']} | Top-K: {top_k} | Cache: {cache_str} ({CACHE_VERSION}) | Time: {elapsed:.3f} s"
        )

        if contextual_meta["sample_span"] is not None:
            word, (s_i, e_i, slen) = contextual_meta["sample_span"]
            lines.append(f"Span Check:    '{word}' -> isolated [{s_i}:{e_i}] ({e_i - s_i} tok) out of seq_len={slen}")

        if layers:
            lines.append("")
            lines.append("--- LoRA Layer Breakdown ---")
            for role in (
                "token_embed", "text_encoder_early", "text_encoder_deep",
                "cross_attn_text", "dit_text_input", "dit_text_secondary",
                "dit_block0", "dit_joint_early", "diffusion_deep", "non_residual",
            ):
                cnt = role_counts.get(role, 0)
                if cnt > 0:
                    note = " (excluded from text probe)" if role == "non_residual" else ""
                    lines.append(f"  [{role:<18}] {cnt:4d} layers{note}")

        lines.append("")
        lines.append("--- Metadata Inspection (.safetensors header) ---")
        if meta_info["has_meta"]:
            if meta_info["title"]:
                lines.append(f"  Title / Name:    {meta_info['title']}")
            if meta_info["base_model"]:
                lines.append(f"  Base Model:      {meta_info['base_model']}")
            if meta_info["network_info"]:
                lines.append(f"  Network Config:  {meta_info['network_info']}")
            trig = ", ".join(meta_info["trigger_phrases"]) if meta_info["trigger_phrases"] else "(none declared)"
            lines.append(f"  Trigger Phrase:  {trig}")
            if meta_info["top_tags"]:
                tags_fmt = ", ".join(f"{t} ({c})" for t, c in meta_info["top_tags"][:10])
                lines.append(f"  Top Train Tags:  {tags_fmt}")
        else:
            lines.append("  (No metadata header available or stripped)")

        if direct_embed_results:
            lines.append("")
            lines.append("--- Stage 1A: Direct Token Embedding Patches (Exact IDs) ---")
            for res in direct_embed_results:
                lines.append(f"  Layer: {res['layer']} (tokenizer: {res['tokenizer']})")
                for i, item in enumerate(res["items"][:top_k], 1):
                    lines.append(f"  {i:2d}. {item['token']!r:<22} | id={item['id']:<6d} | Z={item['z']:+6.2f} | L2={item['norm']:.5f}")

        if static_vocab_results:
            lines.append("")
            lines.append("--- Stage 1B: Static Full-Vocab Text Encoder Probe ---")
            for res in static_vocab_results:
                scope = "early layers" if res["early_only"] else "all TE layers"
                lines.append(
                    f"  Encoder: {res['encoder']} (vocab={res['vocab_size']}, {res['layers_used']} {scope}, "
                    f"selectivity CV={res['selectivity_cv']:.1f}%)"
                )
                lines.append(f"  Top-{min(top_k, len(res['clean_top']))} Clean Words:")
                for i, item in enumerate(res["clean_top"][:top_k], 1):
                    lines.append(
                        f"  {i:2d}. {item['token'].strip():<22} | Z={item['z']:+6.2f} | Lift={item['lift']:.2f}x | "
                        f"Agree={item['agree']:4.0f}% | id={item['id']}"
                    )
                raw_preview = ", ".join(f"{x['token']!r}({x['z']:+.1f}s)" for x in res["raw_top"][:8])
                lines.append(f"  Raw Top Subtokens: {raw_preview}")

        if contextual_meta["status"] == "ok":
            lines.append("")
            proj_note = f" via {contextual_meta['projector']}" if contextual_meta["projector"] else " (direct match)"
            lines.append(f"--- Stage 2: Visual Concept Probe ({contextual_meta['probed_layers']} layers{proj_note}) ---")
            if contextual_meta["probed_keys"]:
                sample_k = ", ".join(contextual_meta["probed_keys"])
                more = f" (+{contextual_meta['probed_layers'] - len(contextual_meta['probed_keys'])} more)" if contextual_meta["probed_layers"] > len(contextual_meta["probed_keys"]) else ""
                lines.append(f"  Probed Layers:   {sample_k}{more}")
            if contextual_meta.get("block_coverage"):
                probed_note = (
                    f" | Probed from block {contextual_meta['probed_min_block']}"
                    if contextual_meta.get("probed_min_block") is not None
                    else ""
                )
                lines.append(f"  Block Coverage:  {contextual_meta['block_coverage']}{probed_note}")
            lines.append(
                f"  Algorithm: {scoring_method} | Mean Gain: {contextual_meta['baseline_raw']:.5f} | "
                f"Selectivity (CV): {contextual_meta['selectivity_cv']:.1f}%"
            )
            lines.append(f"  Top-{min(top_k, len(contextual_ranked))} Hottest Concepts:")
            for i, item in enumerate(contextual_ranked[:top_k], 1):
                cat_tag = f"[{item['category']}]"
                lines.append(
                    f"  {i:2d}. {cat_tag:<17} {item['concept']:<26} | Z={item['z']:+6.2f} | "
                    f"Lift={item['lift']:.2f}x | Agree={item['agree']:4.0f}%"
                )

            if len(contextual_ranked) >= 10:
                cold_preview = ", ".join(
                    f"{x['concept']} ({x['lift']:.2f}x)" for x in contextual_ranked[-5:][::-1]
                )
                lines.append(f"  Coldest / Anti-Activating: {cold_preview}")

            if category_stats:
                lines.append("")
                lines.append("--- Semantic Domain Profile (Robust Top-20% Mean Z-Score) ---")
                max_z = max(max(c["domain_score"] for c in category_stats), 1.0)
                for c in category_stats:
                    bar_len = int(max(0.0, min(1.0, c["domain_score"] / max_z)) * 12)
                    bar = ("#" * bar_len).ljust(12, ".")
                    ex = ", ".join(c["examples"])
                    lines.append(f"  {c['category']:<16} | {bar} | {c['domain_score']:+5.2f} ({ex})")

        if custom_ranked:
            lines.append("")
            lines.append("--- Custom Candidate Check ---")
            for i, item in enumerate(custom_ranked, 1):
                lines.append(f"  {i:2d}. {item['candidate']:<28} | Z={item['z']:+6.2f} | Lift={item['lift']:.2f}x")

        lines.append("")
        lines.append("--- Synthesized Output ---")
        if domain_only:
            lines.append(f"  Mode: DOMAIN-ONLY (Noise Guard: {'; '.join(guard_reasons)})")
            lines.append("  Note: Specific token synthesis suppressed to prevent noise hallucinations.")
            lines.append(f"  >>> {suggested_prompt}")
        elif suggested_prompt:
            lines.append(f"  Mode: FULL PROMPT | Style: {prompt_style} | Source: {prompt_source} | Top-K Budget: {top_k}")
            if verify_lift is not None:
                lines.append(f"  Verified Activation Lift: {verify_lift:.2f}x over mean baseline (Z={verify_z:+.2f})")
            lines.append(f"  >>> {suggested_prompt}")
        else:
            lines.append("  (No output synthesized — see Diagnostics below)")

        if diagnostics:
            lines.append("")
            lines.append("--- Diagnostics & Warnings ---")
            for d in diagnostics:
                lines.append(f"  - {d}")

        return "\n".join(lines)