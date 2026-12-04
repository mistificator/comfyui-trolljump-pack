import os
import re
import json
import time
import math
import struct
import hashlib
import collections

import torch
import torch.nn as nn
import folder_paths
import comfy.utils
import comfy.model_management

try:
    from safetensors.torch import save_file as st_save_file, load_file as st_load_file
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False


CACHE_VERSION = "v1"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")

# Curated multi-category concept bank for universal contextual probing
CURATED_CONCEPTS = {
    "subject": [
        "woman", "man", "young woman", "girl", "boy", "portrait", "close-up face",
        "full body", "couple", "elderly person", "cat", "dog", "wolf", "dragon",
        "bird", "horse", "robot", "mecha", "cyborg", "monster", "car", "motorcycle",
        "spaceship", "architecture", "castle", "house", "food", "flower", "tree",
        "sword", "guitar", "jewelry", "still life", "crowd", "silhouette",
    ],
    "style": [
        "photorealistic", "candid photograph", "film photography", "anime", "manga",
        "cel shading", "digital illustration", "oil painting", "watercolor",
        "charcoal sketch", "pencil drawing", "ink drawing", "3d render",
        "octane render", "unreal engine", "claymation", "pixel art", "voxel art",
        "comic book", "pop art", "art nouveau", "baroque", "impressionism",
        "surrealism", "minimalism", "cyberpunk", "steampunk", "gothic",
        "fantasy art", "sci-fi concept art", "vintage retro", "poster art",
        "flat vector", "chibi", "dark fantasy",
    ],
    "appearance": [
        "long hair", "short hair", "blonde hair", "dark hair", "red hair",
        "silver hair", "curly hair", "braids", "ponytail", "freckles",
        "blue eyes", "green eyes", "glowing eyes", "glasses", "beard",
        "mustache", "tattoo", "scar", "makeup", "red lipstick", "pale skin",
        "tanned skin", "muscular", "athletic", "wings",
    ],
    "clothing": [
        "evening dress", "casual outfit", "business suit", "leather jacket",
        "denim jacket", "hoodie", "t-shirt", "jeans", "school uniform", "kimono",
        "medieval armor", "tactical gear", "futuristic suit", "cloak", "wizard robe",
        "swimsuit", "lingerie", "gothic dress", "wedding dress", "hat", "helmet",
        "crown", "sunglasses", "boots", "necklace",
    ],
    "setting": [
        "city street", "alleyway", "neon city", "forest", "mountains", "beach",
        "ocean", "desert", "snowy landscape", "bedroom", "living room", "cafe",
        "library", "studio backdrop", "white background", "black background",
        "castle interior", "cathedral", "ancient ruins", "outer space", "underwater",
        "garden", "sunset sky", "rainy street", "foggy woods",
    ],
    "lighting_camera": [
        "cinematic lighting", "studio lighting", "natural window light", "golden hour",
        "dramatic shadows", "chiaroscuro", "rim lighting", "backlit", "neon glow",
        "candlelight", "soft diffused light", "overcast light", "bokeh",
        "shallow depth of field", "close-up shot", "wide angle", "macro photography",
        "fisheye lens", "dutch angle", "top-down view", "film grain", "35mm lens",
        "85mm portrait", "monochrome black and white", "high contrast",
    ],
    "mood_aesthetic": [
        "vibrant colors", "pastel palette", "muted earthy tones", "neon palette",
        "warm tones", "cool blue tones", "ethereal dreamy", "dark moody",
        "horror creepy", "cozy peaceful", "epic dramatic", "gritty raw",
        "glossy shiny", "matte texture", "ornate intricate", "weathered worn",
        "minimalist clean", "dynamic motion", "soft focus", "razor sharp focus",
        "heavy brushstrokes", "halftone dots", "glitch effect",
        "cinematic color grading", "high detail",
    ],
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
    "text_encoder_deep": 1.2,
    "dit_joint_early": 1.0,
    "diffusion_deep": 0.35,
}


# ---------------------------------------------------------------------------
# Metadata & LoRA parsing utilities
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

    # Collect explicit trigger fields if present
    for key in ("modelspec.trigger_phrase", "trigger_word", "trigger_words", "activation text", "ss_trigger_word"):
        val = meta.get(key)
        if val:
            parts = [p.strip() for p in str(val).split(",") if p.strip()]
            for p in parts:
                if p not in info["trigger_phrases"]:
                    info["trigger_phrases"].append(p)

    # Parse Kohya-style ss_tag_frequency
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


def _classify_layer_role(key, out_dim, in_dim):
    """Classify a LoRA layer's architectural role from its key name."""
    kl = key.lower()

    # Token embedding tables (rare, e.g. pivotal tuning / TI-like patches)
    if any(x in kl for x in ("token_embedding", "embed_tokens", "word_embeddings", "shared.weight")) or kl.endswith("shared"):
        if max(out_dim, in_dim) >= 8000:
            return "token_embed"

    # Text encoder layers (CLIP / T5 / Qwen / Gemma / Llama)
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

    # UNet cross-attention K/V projections (receive text embeddings directly)
    if (
        ("attn2" in kl or "cross_attn" in kl or "crossattn" in kl)
        and any(x in kl for x in ("to_k", "to_v", ".k.", ".v.", "k_proj", "v_proj", "wk", "wv", "add_k", "add_v"))
    ):
        return "cross_attn_text"

    # DiT text input / text stream modules (FLUX, ZIT, Krea 2, SD3, Wan, Hunyuan)
    if any(
        x in kl for x in (
            "txt_in", "cap_embedder", "context_embedder", "text_embedding",
            "txtfusion", "context_refiner", "txt_attn", "txt_mlp", "txt_mod",
            "text_proj", "txt_proj", "cond_proj", "y_embedder", "vector_in",
            "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
        )
    ):
        return "dit_text_input"

    # Early transformer blocks right after text projection (blocks 0..2)
    if re.search(r"(blocks|double_blocks|joint_blocks|transformer_blocks|single_blocks|layers)[._][012]\b", kl):
        return "dit_joint_early"

    return "diffusion_deep"


def _compute_lowrank_rms(up, down, scale):
    """Exact RMS of (scale * up @ down) via tiny r x r Gram matrices on CPU."""
    try:
        B = up.detach().float()
        A = down.detach().float()
        m, r = B.shape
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

    # Verify inner rank dimension matches; swap if trainer flipped A/B naming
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
    for k in lora_data.keys():
        if not isinstance(lora_data[k], torch.Tensor):
            continue
        for s in all_suffixes:
            if k.endswith(s):
                base = k[:-len(s)]
                base_keys.setdefault(base, {})[s] = lora_data[k]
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

    for key, patch_list in patcher.patches.items():
        clean_key = key[:-7] if key.endswith(".weight") else key
        if prefix_hint and not clean_key.lower().startswith(prefix_hint):
            tagged_key = f"{prefix_hint}.{clean_key}"
        else:
            tagged_key = clean_key

        for patch in patch_list:
            try:
                strength_patch = float(patch[0])
                patch_data = patch[1]
                strength_model = float(patch[2]) if len(patch) > 2 else 1.0
                strength = strength_patch * strength_model
                if abs(strength) < 1e-8:
                    continue

                if isinstance(patch_data, tuple) and len(patch_data) >= 2 and isinstance(patch_data[0], str):
                    patch_weights = patch_data[1]
                else:
                    patch_weights = patch_data

                if hasattr(patch_weights, "weights") and isinstance(patch_weights.weights, tuple):
                    patch_weights = patch_weights.weights

                if not isinstance(patch_weights, (tuple, list)):
                    skipped += 1
                    continue

                if len(patch_weights) == 1 and isinstance(patch_weights[0], torch.Tensor):
                    d = patch_weights[0].detach()
                    if d.ndim == 4 and d.shape[2] == 1 and d.shape[3] == 1:
                        d = d.squeeze(-1).squeeze(-1)
                    if d.ndim == 2:
                        grouped_diff[tagged_key].append(d.float() * strength)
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
                    grouped_lowrank[tagged_key].append((up_2d.detach(), down_2d.detach(), scale))
                else:
                    skipped += 1
            except Exception:
                skipped += 1

    layers = []
    # Concatenate stacked low-rank patches along rank dim for exact additive evaluation
    for key, items in grouped_lowrank.items():
        try:
            # Group by matching (out_dim, in_dim) to stay safe with sliced QKV offsets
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

    for key, diffs in grouped_diff.items():
        try:
            d_sum = sum(diffs)
            out_dim, in_dim = d_sum.shape
            rms = float(d_sum.pow(2).mean().sqrt().item())
            if rms <= 1e-10:
                continue
            layers.append({
                "key": key,
                "role": _classify_layer_role(key, out_dim, in_dim),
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
# CLIP / Tokenizer introspection & caching
# ---------------------------------------------------------------------------

def _discover_clip_components(clip):
    """Discover all sub-tokenizers and input nn.Embedding tables inside a ComfyUI CLIP."""
    tokenizers = {}
    embeddings = []

    if clip is None:
        return tokenizers, embeddings

    # 1. Inspect clip.tokenizer recursively (depth-limited)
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

    # 2. Inspect clip.cond_stage_model for large vocabulary nn.Embedding tables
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

        # Bonus for matching encoder sub-name (clip_l, clip_g, t5xxl, qwen, gemma)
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
    # Require at least 2 alphabetic characters
    alpha_cnt = sum(1 for c in s if c.isalpha())
    if alpha_cnt < 2:
        return False
    if s.lower() in STOP_WORDS:
        return False
    return True


def _extract_clean_vocab_words(tokenizers, max_words=1500, exclude_set=None):
    """Pull clean whole-word English vocabulary candidates from the active tokenizer."""
    exclude = {w.lower() for w in (exclude_set or set())}
    if not tokenizers:
        return []

    # Pick the largest vocabulary tokenizer (e.g., Qwen/Gemma/T5/CLIP)
    best_tinfo = max(tokenizers.values(), key=lambda x: x["vocab_size"])
    hf_tok = best_tinfo["hf_tok"]
    if not hasattr(hf_tok, "get_vocab"):
        return []

    try:
        vocab = hf_tok.get_vocab()
    except Exception:
        return []

    word_re = re.compile(r"^[A-Za-z]{3,16}$")
    candidates = []
    seen = set()

    # Sort by token ID: lower IDs in BPE/SentencePiece are higher-frequency whole words
    sorted_items = sorted(vocab.items(), key=lambda kv: kv[1])
    for raw_tok, _tid in sorted_items:
        if not isinstance(raw_tok, str):
            continue
        # Prefer whole-word boundary markers (CLIP </w>, GPT/Qwen Ġ, SentencePiece ▁)
        is_whole = raw_tok.endswith("</w>") or raw_tok.startswith("Ġ") or raw_tok.startswith("▁")
        clean = raw_tok.replace("</w>", "").replace("Ġ", "").replace("▁", "").strip()
        if not is_whole and len(clean) < 5:
            continue
        if not word_re.match(clean):
            continue
        low = clean.lower()
        if low in STOP_WORDS or low in exclude or low in seen:
            continue
        seen.add(low)
        candidates.append(low)
        if len(candidates) >= max_words:
            break

    return candidates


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


def _extract_concept_vector(cond, tokens, prefix_ids, fallback_start=0):
    """Extract a single 1D vector [d_cond] representing the concept span in cond."""
    # cond shape: [1, seq_len, d_cond] or [seq_len, d_cond]
    if cond.ndim == 3:
        seq = cond[0]
    elif cond.ndim == 2:
        seq = cond
    else:
        return cond.reshape(-1).float().cpu()

    seq_len = seq.shape[0]
    ids = _extract_token_id_list(tokens, seq_len)

    start_idx = fallback_start
    end_idx = seq_len

    if ids is not None and len(ids) == seq_len:
        # Find trailing repeated pad/eos run
        last_id = ids[-1]
        active_end = seq_len
        while active_end > 1 and ids[active_end - 1] == last_id:
            active_end -= 1
        # Keep the single EOS/last token only if no earlier tokens exist
        if active_end < seq_len and active_end > 1:
            end_idx = active_end
        else:
            end_idx = seq_len

        # Find first index where concept tokens diverge from the template prefix
        if prefix_ids is not None:
            div_idx = 0
            limit = min(len(ids), len(prefix_ids), end_idx)
            while div_idx < limit and ids[div_idx] == prefix_ids[div_idx]:
                div_idx += 1
            if div_idx < end_idx:
                start_idx = div_idx
            elif end_idx > 1:
                start_idx = max(0, end_idx - 2)
        else:
            start_idx = 1 if end_idx > 2 else 0
    else:
        # Fallback for concatenated multi-encoder sequences (e.g. SD3)
        start_idx = min(fallback_start, max(0, seq_len - 1))
        end_idx = seq_len

    start_idx = max(0, min(start_idx, seq_len - 1))
    end_idx = max(start_idx + 1, min(end_idx, seq_len))

    vec = seq[start_idx:end_idx].float().mean(dim=0)
    return vec.detach().cpu()


def _compute_clip_fingerprint(clip, tokenizers, cond_dim, pooled_dim, probe_mode):
    """Build a deterministic cache fingerprint for the current CLIP encoder + probe bank."""
    csm_name = type(getattr(clip, "cond_stage_model", None)).__name__
    tok_name = type(getattr(clip, "tokenizer", None)).__name__
    tok_sig = sorted((k, v["vocab_size"]) for k, v in tokenizers.items())
    sig_str = json.dumps({
        "ver": CACHE_VERSION,
        "csm": csm_name,
        "tok": tok_name,
        "tok_sig": tok_sig,
        "cond_dim": int(cond_dim),
        "pooled_dim": int(pooled_dim) if pooled_dim else 0,
        "mode": probe_mode,
    }, sort_keys=True)
    return hashlib.sha256(sig_str.encode("utf-8")).hexdigest()[:16]


def _build_or_load_probe_bank(clip, tokenizers, probe_mode, use_disk_cache):
    """Return cached or freshly encoded probe bank (concepts, categories, cond_mat, pooled_mat)."""
    template_prefix = "a photo of "
    prefix_cond, prefix_pooled, prefix_tokens = _encode_clip_single(clip, template_prefix)
    cond_dim = prefix_cond.shape[-1]
    pooled_dim = prefix_pooled.shape[-1] if isinstance(prefix_pooled, torch.Tensor) else 0
    prefix_ids = _extract_token_id_list(prefix_tokens, prefix_cond.shape[1] if prefix_cond.ndim == 3 else prefix_cond.shape[0])

    fp = _compute_clip_fingerprint(clip, tokenizers, cond_dim, pooled_dim, probe_mode)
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
                    "prefix_ids": prefix_ids,
                    "template_prefix": template_prefix,
                    "cache_hit": True,
                }
        except Exception:
            pass

    # Assemble concept list
    concepts = []
    categories = []
    seen = set()
    for cat, items in CURATED_CONCEPTS.items():
        for item in items:
            low = item.lower()
            if low not in seen:
                seen.add(low)
                concepts.append(item)
                categories.append(cat)

    if probe_mode.startswith("deep"):
        extra_words = _extract_clean_vocab_words(tokenizers, max_words=1500, exclude_set=seen)
        for w in extra_words:
            concepts.append(w)
            categories.append("vocab")

    total = len(concepts)
    pbar = comfy.utils.ProgressBar(total)
    cond_vecs = []
    pooled_vecs = []

    print(f"[Trolljump Token Probe] Building probe cache ({total} items) for CLIP cond_dim={cond_dim}...")
    with torch.no_grad():
        for concept in concepts:
            text = f"{template_prefix}{concept}"
            c, p, toks = _encode_clip_single(clip, text)
            vec = _extract_concept_vector(c, toks, prefix_ids)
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
        "prefix_ids": prefix_ids,
        "template_prefix": template_prefix,
        "cache_hit": False,
    }


# ---------------------------------------------------------------------------
# DiT text projector auto-detection (safe for MXFP8 / NVFP4 / offloaded models)
# ---------------------------------------------------------------------------

def _get_nested_attr(obj, path):
    cur = obj
    for part in path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def _run_module_safely(mod, x_cpu):
    """Run a small text-projector module safely regardless of device/dtype."""
    params = list(mod.parameters())
    if not params:
        return None
    ref = params[0]
    dev = ref.device
    if dev.type == "meta":
        return None

    # Determine safe floating dtype for inference
    if ref.dtype in (torch.float32, torch.float16, torch.bfloat16):
        if dev.type == "cpu" and ref.dtype == torch.float16:
            # CPU float16 Linear often fails; run on compute device or cast carefully
            work_dtype = torch.float32
        else:
            work_dtype = ref.dtype
    else:
        # Quantized weight (e.g., FP8 / NVFP4 / INT8) - ComfyUI ops accept bf16/fp16
        work_dtype = torch.bfloat16 if dev.type != "cpu" else torch.float32

    chunks = []
    batch_size = 64
    with torch.no_grad():
        for i in range(0, x_cpu.shape[0], batch_size):
            xb = x_cpu[i:i + batch_size]
            try:
                if dev.type == "cpu" and ref.dtype == torch.float16 and isinstance(mod, nn.Linear):
                    yb = nn.functional.linear(
                        xb.float(),
                        mod.weight.detach().float(),
                        mod.bias.detach().float() if mod.bias is not None else None,
                    )
                else:
                    yb = mod(xb.to(device=dev, dtype=work_dtype))
            except Exception:
                # Retry with 3D [B, 1, D] input in case module expects sequence dim
                yb = mod(xb.unsqueeze(1).to(device=dev, dtype=work_dtype)).squeeze(1)

            if isinstance(yb, (tuple, list)):
                yb = yb[0]
            if not isinstance(yb, torch.Tensor):
                return None
            chunks.append(yb.float().detach().cpu())

    return torch.cat(chunks, dim=0)


def _find_and_project_via_model(model, X_cpu, target_dims):
    """Locate a text projector in model.diffusion_model mapping X_cpu -> target_dims."""
    if model is None or X_cpu is None or not target_dims:
        return None, None

    dm = getattr(getattr(model, "model", None), "diffusion_model", None)
    if dm is None:
        return None, None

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

    # Fallback: scan top-level children for Linear/Sequential matching src_dim
    for name, mod in dm.named_children():
        if id(mod) in tested:
            continue
        if isinstance(mod, nn.Linear) and getattr(mod, "in_features", None) == src_dim:
            candidates.append((name, mod))
        elif isinstance(mod, nn.Sequential):
            linears = [m for m in mod.modules() if isinstance(m, nn.Linear)]
            if linears and getattr(linears[0], "in_features", None) == src_dim:
                candidates.append((name, mod))

    dummy = X_cpu[:2]
    for path, mod in candidates:
        try:
            test_out = _run_module_safely(mod, dummy)
            if test_out is not None and test_out.ndim == 2 and test_out.shape[1] in target_dims:
                full_out = _run_module_safely(mod, X_cpu)
                if full_out is not None and full_out.shape[0] == X_cpu.shape[0]:
                    return full_out, path
        except Exception:
            continue

    return None, None


# ---------------------------------------------------------------------------
# Fast Gram-matrix subspace probing math
# ---------------------------------------------------------------------------

def _score_single_layer(layer, X_dev, X_norm, X_cent, X_cent_norm):
    """Compute (raw_gain, contrastive_gain) vectors [N] for one LoRA layer."""
    eps = 1e-8
    if layer["diff"] is not None:
        W = layer["diff"].to(device=X_dev.device, dtype=torch.float32)
        y_raw = X_dev @ W.t()
        raw_gain = torch.linalg.norm(y_raw, dim=-1) / (X_norm + eps)
        y_cent = X_cent @ W.t()
        cent_gain = torch.linalg.norm(y_cent, dim=-1) / (X_cent_norm + eps)
        return raw_gain, cent_gain

    B = layer["up"].to(device=X_dev.device, dtype=torch.float32) * float(layer["scale"])
    A = layer["down"].to(device=X_dev.device, dtype=torch.float32)

    # Tiny r x r Gram matrix: avoids materializing full m x n delta_W
    G_B = B.t() @ B

    # Raw directional response
    Z_raw = X_dev @ A.t()
    sq_raw = torch.sum((Z_raw @ G_B) * Z_raw, dim=-1).clamp_min(0.0)
    raw_gain = torch.sqrt(sq_raw) / (X_norm + eps)

    # Contrastive (mean-centered) directional response
    Z_cent = X_cent @ A.t()
    sq_cent = torch.sum((Z_cent @ G_B) * Z_cent, dim=-1).clamp_min(0.0)
    cent_gain = torch.sqrt(sq_cent) / (X_cent_norm + eps)

    return raw_gain, cent_gain


def _probe_subspace(layers, X_cpu, device, chunk_size=4096):
    """Aggregate contrastive Z-scores and raw activation gains across matching layers."""
    if not layers or X_cpu is None or X_cpu.shape[0] == 0:
        return None

    N = X_cpu.shape[0]
    mu_cpu = X_cpu.mean(dim=0, keepdim=True)
    X_cent_cpu = X_cpu - mu_cpu

    # Evaluate centroid (neutral baseline) once per layer to compute lift
    total_weight = 0.0
    agg_z = torch.zeros(N, dtype=torch.float64)
    agg_raw = torch.zeros(N, dtype=torch.float64)
    agg_lift = torch.zeros(N, dtype=torch.float64)
    baseline_raw_weighted = 0.0

    mu_dev = mu_cpu.to(device=device, dtype=torch.float32)
    mu_norm = torch.linalg.norm(mu_dev, dim=-1).clamp_min(1e-8)

    with torch.no_grad():
        for layer in layers:
            w = ROLE_WEIGHTS.get(layer["role"], 0.5) * max(layer["rms"], 1e-6)

            raw_parts = []
            cent_parts = []
            for start in range(0, N, chunk_size):
                end = min(N, start + chunk_size)
                xb = X_cpu[start:end].to(device=device, dtype=torch.float32)
                xc = X_cent_cpu[start:end].to(device=device, dtype=torch.float32)
                xn = torch.linalg.norm(xb, dim=-1).clamp_min(1e-8)
                xcn = torch.linalg.norm(xc, dim=-1).clamp_min(1e-8)
                rg, cg = _score_single_layer(layer, xb, xn, xc, xcn)
                raw_parts.append(rg.cpu().double())
                cent_parts.append(cg.cpu().double())

            raw_vec = torch.cat(raw_parts, dim=0)
            cent_vec = torch.cat(cent_parts, dim=0)

            # Baseline neutral response on centroid mu
            base_rg, _ = _score_single_layer(layer, mu_dev, mu_norm, mu_dev, mu_norm)
            base_val = max(float(base_rg[0].item()), 1e-8)

            # Standardize contrastive gain into Z-scores per layer so all layers vote fairly
            mean_c = cent_vec.mean()
            std_c = cent_vec.std().clamp_min(1e-8)
            z_vec = (cent_vec - mean_c) / std_c

            agg_z += z_vec * w
            agg_raw += raw_vec * w
            agg_lift += (raw_vec / base_val) * w
            baseline_raw_weighted += base_val * w
            total_weight += w

    if total_weight <= 0:
        return None

    agg_z /= total_weight
    agg_raw /= total_weight
    agg_lift /= total_weight
    baseline_raw = baseline_raw_weighted / total_weight

    # Re-normalize final Z-score distribution cleanly
    final_z = (agg_z - agg_z.mean()) / agg_z.std().clamp_min(1e-8)

    return {
        "z_scores": final_z,
        "raw_scores": agg_raw,
        "lifts": agg_lift,
        "baseline_raw": baseline_raw,
        "raw_std": float(agg_raw.std().item()),
        "mu_cpu": mu_cpu,
    }


def _probe_single_vector_against_baseline(layers, vec_cpu, mu_cpu, baseline_raw, ref_raw_scores, device):
    """Measure actual activation lift and Z-score of a synthesized prompt vector."""
    if not layers or vec_cpu is None:
        return None, None
    x = vec_cpu.reshape(1, -1).to(device=device, dtype=torch.float32)
    xc = (vec_cpu.reshape(1, -1) - mu_cpu).to(device=device, dtype=torch.float32)
    xn = torch.linalg.norm(x, dim=-1).clamp_min(1e-8)
    xcn = torch.linalg.norm(xc, dim=-1).clamp_min(1e-8)

    total_w = 0.0
    raw_sum = 0.0
    with torch.no_grad():
        for layer in layers:
            w = ROLE_WEIGHTS.get(layer["role"], 0.5) * max(layer["rms"], 1e-6)
            rg, _ = _score_single_layer(layer, x, xn, xc, xcn)
            raw_sum += float(rg[0].item()) * w
            total_w += w

    if total_w <= 0:
        return None, None

    prompt_raw = raw_sum / total_w
    lift = prompt_raw / max(baseline_raw, 1e-8)
    ref_mean = float(ref_raw_scores.mean().item())
    ref_std = max(float(ref_raw_scores.std().item()), 1e-8)
    z_val = (prompt_raw - ref_mean) / ref_std
    return lift, z_val


def _scan_direct_token_embeddings(embed_layers, tokenizers, top_k):
    """Exact row-norm scan for LoRAs that directly patch token embedding tables."""
    results = []
    for layer in embed_layers:
        out_dim, in_dim = layer["out_dim"], layer["in_dim"]
        # Determine which axis is the vocabulary dimension
        if layer["diff"] is not None:
            W = layer["diff"].float()
            row_norms = torch.linalg.norm(W, dim=1) if out_dim >= in_dim else torch.linalg.norm(W, dim=0)
        else:
            B = layer["up"].float() * float(layer["scale"])
            A = layer["down"].float()
            if out_dim >= in_dim:
                # Vocab is rows of B: norm of row i = sqrt(B_i (A A^T) B_i^T)
                G_A = A @ A.t()
                row_norms = torch.sqrt(torch.sum((B @ G_A) * B, dim=-1).clamp_min(0.0))
            else:
                # Vocab is cols of A: norm of col j = sqrt(A_j^T (B^T B) A_j)
                G_B = B.t() @ B
                At = A.t()
                row_norms = torch.sqrt(torch.sum((At @ G_B) * At, dim=-1).clamp_min(0.0))

        vsize = row_norms.shape[0]
        # Match tokenizer by vocab size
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
# Prompt synthesis
# ---------------------------------------------------------------------------

def _dedup_phrases(phrases):
    """Deduplicate phrases, dropping shorter items fully contained in longer winners."""
    cleaned = []
    seen = set()
    for p in phrases:
        s = re.sub(r"\s+", " ", str(p).strip())
        if not s:
            continue
        low = s.lower()
        if low in seen:
            continue
        seen.add(low)
        cleaned.append(s)

    final = []
    for i, s in enumerate(cleaned):
        low = s.lower()
        subsumed = False
        for j, other in enumerate(cleaned):
            if i != j and len(other) > len(s) and re.search(rf"\b{re.escape(low)}\b", other.lower()):
                subsumed = True
                break
        if not subsumed:
            final.append(s)
    return final


def _synthesize_activating_prompt(
    prompt_style,
    prompt_source,
    arch_hint,
    meta_info,
    static_winners,
    contextual_ranked,
):
    """Compose a coherent natural or tag-based prompt from top activating signals."""
    # Auto-detect style: CLIP-only SD1.5/SDXL -> tags; LLM-backed DiTs -> natural
    if prompt_style == "auto":
        if any(x in arch_hint.lower() for x in ("sd1.5", "sdxl", "clip-only")):
            eff_style = "tags"
        else:
            eff_style = "natural"
    else:
        eff_style = prompt_style

    triggers = []
    if prompt_source == "weights_and_metadata":
        triggers.extend(meta_info.get("trigger_phrases", [])[:2])
        if not triggers and meta_info.get("top_tags"):
            top_tag = meta_info["top_tags"][0][0]
            if len(top_tag) <= 32:
                triggers.append(top_tag)

    # Add strong outlier tokens from Stage 1 static vocab probe
    for item in static_winners:
        if item["z"] >= 3.5 and _is_clean_word(item["token"]):
            tok = item["token"].strip()
            if tok.lower() not in {t.lower() for t in triggers}:
                triggers.append(tok)
            if len(triggers) >= 3:
                break

    # Bucket contextual winners by category (only keep statistically elevated items)
    by_cat = collections.defaultdict(list)
    for item in contextual_ranked:
        if item["z"] >= 0.85:
            by_cat[item["category"]].append(item["concept"])

    # Ensure we always have at least top-5 concepts even for flat/triggerless style LoRAs
    if not any(by_cat.values()) and contextual_ranked:
        for item in contextual_ranked[:6]:
            by_cat[item["category"]].append(item["concept"])

    subj = _dedup_phrases(by_cat["subject"][:2])
    style = _dedup_phrases(by_cat["style"][:2])
    app = _dedup_phrases(by_cat["appearance"][:3])
    cloth = _dedup_phrases(by_cat["clothing"][:2])
    setting = _dedup_phrases(by_cat["setting"][:2])
    light = _dedup_phrases(by_cat["lighting_camera"][:3])
    mood = _dedup_phrases(by_cat["mood_aesthetic"][:2])
    extra = _dedup_phrases(by_cat["vocab"][:3])

    if eff_style == "tags":
        ordered = triggers + subj + app + cloth + setting + style + light + mood + extra
        final_tags = _dedup_phrases(ordered)[:12]
        if not final_tags:
            return "(insufficient weight signal to synthesize prompt)", eff_style
        return ", ".join(final_tags), eff_style

    # Natural descriptive prompt assembly
    parts = []
    lead_style = " ".join(style[:2]) if style else ""
    lead_subj = ", ".join(subj[:2]) if subj else "a detailed scene"

    if triggers:
        trig_str = ", ".join(triggers)
        if lead_style:
            parts.append(f"{trig_str}, a {lead_style} depiction of {lead_subj}")
        else:
            parts.append(f"{trig_str}, {lead_subj}")
    else:
        if lead_style:
            parts.append(f"A {lead_style} depiction of {lead_subj}")
        else:
            parts.append(f"A detailed view of {lead_subj}")

    if app:
        parts.append(f"featuring {', '.join(app)}")
    if cloth:
        parts.append(f"wearing {', '.join(cloth)}")
    if setting:
        parts.append(f"set in {', '.join(setting)}")
    if light:
        parts.append(f"with {', '.join(light)}")
    if mood:
        parts.append(f"{', '.join(mood)} aesthetic")
    if extra:
        parts.append(f"incorporating {', '.join(extra)}")

    prompt = ", ".join(parts).strip()
    if prompt and not prompt.endswith("."):
        prompt += "."
    return prompt, eff_style


# ---------------------------------------------------------------------------
# ComfyUI Node
# ---------------------------------------------------------------------------

class LoRA_Token_Probe:
    @classmethod
    def INPUT_TYPES(s):
        loras = ["None"] + folder_paths.get_filename_list("loras")
        return {
            "required": {
                "lora_name": (loras, {"default": "None"}),
                "probe_mode": (
                    [
                        "fast (concepts + static vocab)",
                        "deep (concepts + 1500 vocab)",
                        "metadata_only",
                    ],
                    {"default": "fast (concepts + static vocab)"},
                ),
                "prompt_style": (["auto", "natural", "tags"], {"default": "auto"}),
                "prompt_source": (["weights_only", "weights_and_metadata"], {"default": "weights_only"}),
                "top_k": ("INT", {"default": 20, "min": 5, "max": 100, "step": 1}),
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
        if "txtfusion" in keys_joined:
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
        """Pick layers matching input dim, preferring direct text-receiving layers."""
        matching = [
            l for l in layers
            if l["in_dim"] == dim and (not exclude_te or l["role"] not in ("token_embed", "text_encoder_early", "text_encoder_deep"))
        ]
        if not matching:
            return [], False

        # Prefer direct text-interface layers + early blocks over deep visual blocks
        priority_roles = {"cross_attn_text", "dit_text_input", "dit_joint_early"}
        priority_layers = [l for l in matching if l["role"] in priority_roles]
        if priority_layers:
            return priority_layers, False
        # Fallback: only deep diffusion blocks matched (e.g., face-only equalized LoRA)
        return matching, True

    def probe_lora(
        self,
        lora_name,
        probe_mode,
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

        # 1. Load LoRA layers & metadata from highest-priority source
        layers = []
        skipped_layers = 0
        source_label = "None"
        raw_meta = {}

        if lora is not None and isinstance(lora, dict) and len(lora) > 0:
            layers, skipped_layers = _parse_raw_lora_dict(lora)
            source_label = "LORA_MODEL (in-memory)"
            # If user also picked a filename, read metadata only as reference
            if lora_name and lora_name != "None":
                lp = folder_paths.get_full_path("loras", lora_name)
                if lp:
                    raw_meta = _read_safetensors_metadata(lp)
        elif lora_name and lora_name != "None":
            lora_path = folder_paths.get_full_path("loras", lora_name)
            if lora_path is None:
                msg = f"[Trolljump LoRA Token Probe] Error: LoRA file '{lora_name}' not found."
                print(msg)
                return ("", msg)
            raw_meta = _read_safetensors_metadata(lora_path)
            source_label = lora_name
            if probe_mode != "metadata_only":
                lora_sd = comfy.utils.load_torch_file(lora_path, safe_load=True)
                layers, skipped_layers = _parse_raw_lora_dict(lora_sd)
        else:
            # Fallback to active patches on MODEL and/or CLIP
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

        meta_info = _extract_metadata_summary(raw_meta)

        if not layers and probe_mode != "metadata_only":
            log_lines = [
                "=== Trolljump LoRA Token Probe (Experimental) ===",
                f"Source: {source_label}",
                "",
                "No active 2D/1x1 LoRA weights found. Connect LORA_MODEL, pick a lora_name,",
                "or connect a MODEL/CLIP with applied LoRA patches.",
            ]
            log_text = "\n".join(log_lines)
            print(log_text)
            return ("", log_text)

        # Role breakdown
        role_counts = collections.Counter(l["role"] for l in layers)
        diff_count = sum(1 for l in layers if l["diff"] is not None)
        lowrank_count = len(layers) - diff_count

        # 2. Introspect CLIP
        tokenizers, embeddings = _discover_clip_components(clip)
        compute_device = comfy.model_management.get_torch_device()

        # 3. Stage 1: Direct Embedding & Static Full-Vocab TE Scan
        direct_embed_results = []
        static_vocab_results = []
        static_winners_flat = []

        if probe_mode != "metadata_only" and clip is not None:
            # 3A: Direct token_embedding patches
            embed_layers = [l for l in layers if l["role"] == "token_embed"]
            if embed_layers:
                direct_embed_results = _scan_direct_token_embeddings(embed_layers, tokenizers, top_k)
                for res in direct_embed_results:
                    static_winners_flat.extend(res["items"][:5])

            # 3B: Text Encoder layers scanned against full static embedding table
            te_layers = [l for l in layers if l["role"] in ("text_encoder_early", "text_encoder_deep")]
            if te_layers and embeddings:
                for emb_info in embeddings:
                    matched_te = [l for l in te_layers if l["in_dim"] == emb_info["dim"]]
                    if not matched_te:
                        continue
                    # Prefer early TE layers if present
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

                    probe_out = _probe_subspace(active_te, E_cpu, compute_device, chunk_size=8192)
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

                    # Collect top raw tokens and top clean human-readable words
                    scan_k = min(max(top_k * 8, 250), z_scores.shape[0])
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
                        "raw_top": raw_top,
                        "clean_top": clean_top,
                    })
                    static_winners_flat.extend(clean_top[:5])

        # 4. Stage 2: Contextual Concept & Vocabulary Probe (UNet Cross-Attn & DiT Text Stream)
        contextual_ranked = []
        category_stats = []
        custom_ranked = []
        contextual_meta = {
            "status": "skipped",
            "cache_hit": False,
            "projector": None,
            "probed_layers": 0,
            "deep_fallback": False,
            "baseline_raw": 0.0,
            "raw_std": 0.0,
            "cond_dim": 0,
        }
        active_ctx_layers = []
        ctx_probe_out = None
        probe_bank = None
        active_projector_path = None
        used_pooled_branch = False

        if probe_mode != "metadata_only" and clip is not None:
            try:
                probe_bank = _build_or_load_probe_bank(clip, tokenizers, probe_mode, use_disk_cache)
                contextual_meta["cache_hit"] = probe_bank["cache_hit"]
                contextual_meta["cond_dim"] = probe_bank["cond_dim"]

                cond_mat = probe_bank["cond"]
                pooled_mat = probe_bank["pooled"]

                # 4A: Try direct dimension match against diffusion model layers (SD1.5/SDXL attn2, DiT txt_in/cap_embedder)
                X_probe = None
                active_ctx_layers, deep_fb = self._select_best_layers_for_dim(layers, probe_bank["cond_dim"], exclude_te=True)
                if active_ctx_layers:
                    X_probe = cond_mat
                    contextual_meta["deep_fallback"] = deep_fb
                else:
                    # 4B: Try routing cond_mat through model's text projector (ZIT cap_embedder, FLUX txt_in, Krea2 txtfusion.projector)
                    non_te_dims = {
                        l["in_dim"] for l in layers
                        if l["role"] not in ("token_embed", "text_encoder_early", "text_encoder_deep")
                    }
                    proj_X, proj_path = _find_and_project_via_model(model, cond_mat, non_te_dims)
                    if proj_X is not None:
                        active_ctx_layers, deep_fb = self._select_best_layers_for_dim(layers, proj_X.shape[1], exclude_te=True)
                        if active_ctx_layers:
                            X_probe = proj_X
                            active_projector_path = proj_path
                            contextual_meta["projector"] = proj_path
                            contextual_meta["deep_fallback"] = deep_fb

                    # 4C: Try pooled CLIP output (e.g. vector_in / y_embedder)
                    if X_probe is None and pooled_mat is not None:
                        active_ctx_layers, deep_fb = self._select_best_layers_for_dim(layers, pooled_mat.shape[1], exclude_te=True)
                        if active_ctx_layers:
                            X_probe = pooled_mat
                            used_pooled_branch = True
                            contextual_meta["projector"] = "pooled_output"
                            contextual_meta["deep_fallback"] = deep_fb

                    # 4D: Fallback if LoRA ONLY has TE layers matching cond_dim
                    if X_probe is None:
                        te_match = [l for l in layers if l["in_dim"] == probe_bank["cond_dim"]]
                        if te_match:
                            active_ctx_layers = te_match
                            X_probe = cond_mat
                            contextual_meta["projector"] = "text_encoder_direct"

                if X_probe is not None and active_ctx_layers:
                    ctx_probe_out = _probe_subspace(active_ctx_layers, X_probe, compute_device)
                    if ctx_probe_out is not None:
                        contextual_meta["status"] = "ok"
                        contextual_meta["probed_layers"] = len(active_ctx_layers)
                        contextual_meta["baseline_raw"] = ctx_probe_out["baseline_raw"]
                        contextual_meta["raw_std"] = ctx_probe_out["raw_std"]

                        z_scores = ctx_probe_out["z_scores"]
                        lifts = ctx_probe_out["lifts"]
                        raw_scores = ctx_probe_out["raw_scores"]

                        order = torch.argsort(z_scores, descending=True).tolist()
                        for idx in order:
                            contextual_ranked.append({
                                "concept": probe_bank["concepts"][idx],
                                "category": probe_bank["categories"][idx],
                                "z": float(z_scores[idx].item()),
                                "lift": float(lifts[idx].item()),
                                "raw": float(raw_scores[idx].item()),
                            })

                        # Per-category summary (mean of top-3 Z-scores per category)
                        cat_buckets = collections.defaultdict(list)
                        for item in contextual_ranked:
                            if item["category"] != "vocab":
                                cat_buckets[item["category"]].append(item)
                        for cat, items in cat_buckets.items():
                            top3 = items[:3]
                            mean_z = sum(x["z"] for x in top3) / max(1, len(top3))
                            category_stats.append({
                                "category": cat,
                                "mean_top3_z": mean_z,
                                "examples": [x["concept"] for x in top3],
                            })
                        category_stats.sort(key=lambda x: x["mean_top3_z"], reverse=True)

                        if contextual_meta["deep_fallback"]:
                            diagnostics.append(
                                "Only deep diffusion blocks matched (no early text-stream layers in this LoRA). "
                                "Results reflect coarse visual-semantic alignment and may be noisier."
                            )

                        # 4E: Evaluate user's custom_probe_words if provided
                        custom_list = [w.strip() for w in re.split(r"[,\n;]+", custom_probe_words or "") if w.strip()]
                        if custom_list:
                            dm = getattr(getattr(model, "model", None), "diffusion_model", None) if model is not None else None
                            proj_mod = _get_nested_attr(dm, active_projector_path) if (dm is not None and active_projector_path) else None
                            for cand in custom_list:
                                try:
                                    c, p, toks = _encode_clip_single(clip, f"{probe_bank['template_prefix']}{cand}")
                                    vec = p.reshape(1, -1).float().cpu() if (used_pooled_branch and isinstance(p, torch.Tensor)) else _extract_concept_vector(c, toks, probe_bank["prefix_ids"]).unsqueeze(0)
                                    if proj_mod is not None:
                                        vec = _run_module_safely(proj_mod, vec)
                                    if vec is not None:
                                        c_lift, c_z = _probe_single_vector_against_baseline(
                                            active_ctx_layers, vec, ctx_probe_out["mu_cpu"],
                                            ctx_probe_out["baseline_raw"], ctx_probe_out["raw_scores"], compute_device
                                        )
                                        if c_lift is not None:
                                            custom_ranked.append({"candidate": cand, "z": c_z, "lift": c_lift})
                                except Exception:
                                    pass
                            custom_ranked.sort(key=lambda x: x["z"], reverse=True)
                else:
                    non_te_dims = sorted({
                        l["in_dim"] for l in layers
                        if l["role"] not in ("token_embed", "text_encoder_early", "text_encoder_deep")
                    })
                    contextual_meta["status"] = "dim_mismatch"
                    diagnostics.append(
                        f"Dimension mismatch: CLIP output dim={probe_bank['cond_dim']}, while LoRA diffusion layers "
                        f"expect in_dim in {non_te_dims[:6]}. Connect the base MODEL pin so the node can route "
                        f"embeddings through the model's text projector (cap_embedder / txt_in / txtfusion.projector)."
                    )
            except Exception as e:
                contextual_meta["status"] = "error"
                diagnostics.append(f"Contextual probe error: {e}")
        elif clip is None and probe_mode != "metadata_only":
            diagnostics.append("CLIP pin is not connected. Connect CLIP for weight probing (only metadata checked).")

        # 5. Synthesize optimal activating prompt & self-verify
        arch_hint = self._detect_architecture_hint(layers, tokenizers, contextual_meta["cond_dim"])
        suggested_prompt, eff_style = _synthesize_activating_prompt(
            prompt_style=prompt_style,
            prompt_source=prompt_source,
            arch_hint=arch_hint,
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
            and not suggested_prompt.startswith("(")
        ):
            try:
                c, p, toks = _encode_clip_single(clip, suggested_prompt)
                if used_pooled_branch and isinstance(p, torch.Tensor):
                    p_vec = p.reshape(1, -1).float().cpu()
                else:
                    p_vec = _extract_concept_vector(c, toks, None).unsqueeze(0)
                if active_projector_path and model is not None:
                    dm = getattr(getattr(model, "model", None), "diffusion_model", None)
                    proj_mod = _get_nested_attr(dm, active_projector_path) if dm is not None else None
                    if proj_mod is not None:
                        p_vec = _run_module_safely(proj_mod, p_vec)
                if p_vec is not None:
                    verify_lift, verify_z = _probe_single_vector_against_baseline(
                        active_ctx_layers,
                        p_vec,
                        ctx_probe_out["mu_cpu"],
                        ctx_probe_out["baseline_raw"],
                        ctx_probe_out["raw_scores"],
                        compute_device,
                    )
            except Exception:
                pass

        elapsed = time.perf_counter() - t0

        # 6. Format human-readable monospace log
        lines = []
        lines.append("=== Trolljump LoRA Token Probe (Experimental) ===")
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
        lines.append(f"Probe Mode:    {probe_mode} | Cache: {cache_str} | Time: {elapsed:.3f} s")

        if layers:
            lines.append("")
            lines.append("--- LoRA Layer Breakdown ---")
            for role in (
                "token_embed", "text_encoder_early", "text_encoder_deep",
                "cross_attn_text", "dit_text_input", "dit_joint_early", "diffusion_deep",
            ):
                cnt = role_counts.get(role, 0)
                if cnt > 0:
                    lines.append(f"  [{role:<18}] {cnt:4d} layers")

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
                    f"  Encoder: {res['encoder']} (vocab={res['vocab_size']}, {res['layers_used']} {scope})"
                )
                lines.append("  Top Clean Words:")
                for i, item in enumerate(res["clean_top"][:min(top_k, 15)], 1):
                    lines.append(
                        f"  {i:2d}. {item['token'].strip():<22} | Z={item['z']:+6.2f} | Lift={item['lift']:.2f}x | id={item['id']}"
                    )
                raw_preview = ", ".join(f"{x['token']!r}({x['z']:+.1f}s)" for x in res["raw_top"][:8])
                lines.append(f"  Raw Top Subtokens: {raw_preview}")

        if contextual_meta["status"] == "ok":
            lines.append("")
            proj_note = f" via {contextual_meta['projector']}" if contextual_meta["projector"] else " (direct match)"
            lines.append(f"--- Stage 2: Contextual Concept Probe ({contextual_meta['probed_layers']} layers{proj_note}) ---")
            lines.append(
                f"  Neutral Baseline Gain: {contextual_meta['baseline_raw']:.5f} | Spread (std): {contextual_meta['raw_std']:.5f}"
            )
            lines.append(f"  Top-{min(top_k, len(contextual_ranked))} Hottest Concepts (Contrastive Z-Score):")
            for i, item in enumerate(contextual_ranked[:top_k], 1):
                cat_tag = f"[{item['category']}]"
                lines.append(
                    f"  {i:2d}. {cat_tag:<17} {item['concept']:<24} | Z={item['z']:+6.2f} | Lift={item['lift']:.2f}x"
                )

            if category_stats:
                lines.append("")
                lines.append("--- Semantic Category Profile (Mean Top-3 Z-Score) ---")
                max_z = max(max(c["mean_top3_z"] for c in category_stats), 1.0)
                for c in category_stats:
                    bar_len = int(max(0.0, min(1.0, c["mean_top3_z"] / max_z)) * 12)
                    bar = ("#" * bar_len).ljust(12, ".")
                    ex = ", ".join(c["examples"])
                    lines.append(f"  {c['category']:<16} | {bar} | {c['mean_top3_z']:+5.2f} ({ex})")

        if custom_ranked:
            lines.append("")
            lines.append("--- Custom Candidate Check ---")
            for i, item in enumerate(custom_ranked, 1):
                lines.append(f"  {i:2d}. {item['candidate']:<28} | Z={item['z']:+6.2f} | Lift={item['lift']:.2f}x")

        lines.append("")
        lines.append("--- Synthesized Optimal Activating Prompt ---")
        lines.append(f"  Style: {eff_style} | Source: {prompt_source}")
        if verify_lift is not None:
            lines.append(f"  Verified Activation Lift: {verify_lift:.2f}x over neutral baseline (Z={verify_z:+.2f})")
        lines.append(f"  >>> {suggested_prompt}")

        if diagnostics:
            lines.append("")
            lines.append("--- Diagnostics & Warnings ---")
            for d in diagnostics:
                lines.append(f"  - {d}")

        log_text = "\n".join(lines)
        print("\n" + log_text + "\n")
        return (suggested_prompt, log_text)