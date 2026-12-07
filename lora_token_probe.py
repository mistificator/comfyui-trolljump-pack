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
import torch.nn.functional as F
import folder_paths
import comfy.utils
import comfy.model_management

try:
    from safetensors.torch import save_file as st_save_file, load_file as st_load_file
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False


CACHE_VERSION = "v3"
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
    "dit_block0": 2.0,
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


def _classify_layer_role(key, out_dim, in_dim):
    """Classify a LoRA layer's architectural role from its key name."""
    kl = key.lower()

    if any(x in kl for x in ("token_embedding", "embed_tokens", "word_embeddings", "shared.weight")) or kl.endswith("shared"):
        if max(out_dim, in_dim) >= 8000:
            return "token_embed"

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

    if any(
        x in kl for x in (
            "txt_in", "cap_embedder", "context_embedder", "text_embedding",
            "txtfusion", "context_refiner", "txt_attn", "txt_mlp", "txt_mod",
            "text_proj", "txt_proj", "cond_proj", "y_embedder", "vector_in",
            "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
        )
    ):
        return "dit_text_input"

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
    for key, items in grouped_lowrank.items():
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


def _extract_clean_vocab_words(tokenizers, max_words=1500, exclude_set=None):
    """Pull clean whole-word English vocabulary candidates from the active tokenizer."""
    exclude = {w.lower() for w in (exclude_set or set())}
    if not tokenizers:
        return []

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

    sorted_items = sorted(vocab.items(), key=lambda kv: kv[1])
    for raw_tok, _tid in sorted_items:
        if not isinstance(raw_tok, str):
            continue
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


def _strip_trailing_pads(ids):
    """Trim repeated trailing pad/EOS tokens (e.g., CLIP 77-token padding)."""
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


def _extract_concept_vector(cond, tokens, ref_ids):
    """Isolate concept tokens by stripping both common prefix and common suffix (handles left-trimmed chat templates & CLIP pad)."""
    if cond.ndim == 3:
        seq = cond[0]
    elif cond.ndim == 2:
        seq = cond
    else:
        return cond.reshape(-1).float().cpu()

    seq_len = seq.shape[0]
    ids = _extract_token_id_list(tokens, seq_len)

    start_idx = 0
    end_idx = seq_len

    if ids is not None and len(ids) >= seq_len:
        # ComfyUI LLM encoders (Qwen/Lumina2) may drop leading system-prompt tokens from cond
        left_trim = len(ids) - seq_len
        ids_clean = _strip_trailing_pads(ids)
        active_end = len(ids_clean)

        if ref_ids is not None:
            ref_clean = _strip_trailing_pads(ref_ids)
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

            adj_s = s - left_trim
            adj_e = e - left_trim
            if 0 <= adj_s < adj_e <= seq_len:
                start_idx, end_idx = adj_s, adj_e
            elif left_trim == 0:
                start_idx = max(0, min(s, seq_len - 1))
                end_idx = max(start_idx + 1, min(e, seq_len))
        else:
            adj_s = max(0, (1 if active_end > 2 else 0) - left_trim)
            adj_e = min(seq_len, max(adj_s + 1, active_end - left_trim))
            start_idx, end_idx = adj_s, adj_e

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
    empty_cond, _, empty_tokens = _encode_clip_single(clip, "")
    cond_dim = prefix_cond.shape[-1]
    pooled_dim = prefix_pooled.shape[-1] if isinstance(prefix_pooled, torch.Tensor) else 0

    prefix_seq_len = prefix_cond.shape[1] if prefix_cond.ndim == 3 else prefix_cond.shape[0]
    empty_seq_len = empty_cond.shape[1] if empty_cond.ndim == 3 else empty_cond.shape[0]
    prefix_ids = _extract_token_id_list(prefix_tokens, prefix_seq_len)
    empty_ids = _extract_token_id_list(empty_tokens, empty_seq_len)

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
                    "empty_ids": empty_ids,
                    "template_prefix": template_prefix,
                    "cache_hit": True,
                }
        except Exception:
            pass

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

    print(f"[Trolljump Token Probe] Building probe cache {CACHE_VERSION} ({total} items) for CLIP cond_dim={cond_dim}...")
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
        "empty_ids": empty_ids,
        "template_prefix": template_prefix,
        "cache_hit": False,
    }


# ---------------------------------------------------------------------------
# DiT text projector auto-detection & safe float32 evaluation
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

    # Linear layers (covers nn.Linear and comfy.ops Linear/FP8Linear)
    if isinstance(mod, nn.Linear) or (
        "linear" in cls_name and hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor) and mod.weight.ndim == 2
    ):
        scale = getattr(mod, "scale_weight", getattr(mod, "weight_scale", None))
        w = _to_fp32_tensor(mod.weight, x_dev.device, scale=scale)
        b = _to_fp32_tensor(getattr(mod, "bias", None), x_dev.device)
        return F.linear(x_dev, w, b)

    # RMSNorm (Lumina2 / ZIT / Qwen / Flux / Krea2)
    if "rmsnorm" in cls_name:
        eps = float(getattr(mod, "eps", getattr(mod, "variance_epsilon", 1e-6)))
        rms = torch.rsqrt(x_dev.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = x_dev * rms
        w_raw = getattr(mod, "weight", None)
        if w_raw is not None:
            w = _to_fp32_tensor(w_raw, x_dev.device)
            out = out * w
        return out

    # LayerNorm
    if isinstance(mod, nn.LayerNorm) or "layernorm" in cls_name:
        eps = float(getattr(mod, "eps", 1e-5))
        norm_shape = tuple(getattr(mod, "normalized_shape", (x_dev.shape[-1],)))
        w = _to_fp32_tensor(getattr(mod, "weight", None), x_dev.device)
        b = _to_fp32_tensor(getattr(mod, "bias", None), x_dev.device)
        return F.layer_norm(x_dev, norm_shape, w, b, eps)

    # Activations & Dropout
    if isinstance(mod, nn.Dropout):
        return x_dev
    if isinstance(mod, (nn.SiLU, nn.GELU, nn.ReLU, nn.Tanh, nn.Identity, nn.Mish)):
        return mod(x_dev)

    # FLUX / SD3 MLPEmbedder pattern (in_layer -> silu -> out_layer)
    if hasattr(mod, "in_layer") and hasattr(mod, "out_layer"):
        h = _eval_module_fp32(mod.in_layer, x_dev)
        act = getattr(mod, "silu", F.silu)
        h = act(h)
        return _eval_module_fp32(mod.out_layer, h)

    # Fallback: direct forward pass using module's native device & dtype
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
# Fast Gram-matrix subspace probing math (single-slice & multi-layer slice)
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

    G_B = B.t() @ B

    Z_raw = X_dev @ A.t()
    sq_raw = torch.sum((Z_raw @ G_B) * Z_raw, dim=-1).clamp_min(0.0)
    raw_gain = torch.sqrt(sq_raw) / (X_norm + eps)

    Z_cent = X_cent @ A.t()
    sq_cent = torch.sum((Z_cent @ G_B) * Z_cent, dim=-1).clamp_min(0.0)
    cent_gain = torch.sqrt(sq_cent) / (X_cent_norm + eps)

    return raw_gain, cent_gain


def _probe_subspace(layers, X_cpu, device, chunk_size=4096):
    """Aggregate contrastive Z-scores and raw activation gains across matching layers for [N, d]."""
    if not layers or X_cpu is None or X_cpu.shape[0] == 0:
        return None

    N = X_cpu.shape[0]
    mu_cpu = X_cpu.mean(dim=0, keepdim=True)
    X_cent_cpu = X_cpu - mu_cpu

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

            base_rg, _ = _score_single_layer(layer, mu_dev, mu_norm, mu_dev, mu_norm)
            base_val = max(float(base_rg[0].item()), 1e-8)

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

    final_z = (agg_z - agg_z.mean()) / agg_z.std().clamp_min(1e-8)

    return {
        "z_scores": final_z,
        "raw_scores": agg_raw,
        "lifts": agg_lift,
        "baseline_raw": baseline_raw,
        "raw_std": float(agg_raw.std().item()),
        "mu_cpu": mu_cpu,
    }


def _probe_subspace_multislice(layers, X_slices_cpu, device, chunk_size=4096):
    """Probe [N, K, d] embeddings, centering each LLM layer slice independently before aggregation."""
    if not layers or X_slices_cpu is None or X_slices_cpu.shape[0] == 0:
        return None

    K = X_slices_cpu.shape[1]
    if K == 1:
        out = _probe_subspace(layers, X_slices_cpu[:, 0, :], device, chunk_size=chunk_size)
        if out is not None:
            out["mu_slices"] = out["mu_cpu"]  # [1, d]
        return out

    z_list, raw_list, lift_list, base_list, mu_list = [], [], [], [], []
    for k in range(K):
        res_k = _probe_subspace(layers, X_slices_cpu[:, k, :], device, chunk_size=chunk_size)
        if res_k is None:
            continue
        z_list.append(res_k["z_scores"])
        raw_list.append(res_k["raw_scores"])
        lift_list.append(res_k["lifts"])
        base_list.append(res_k["baseline_raw"])
        mu_list.append(res_k["mu_cpu"].squeeze(0))

    if not z_list:
        return None

    z_mean = sum(z_list) / len(z_list)
    final_z = (z_mean - z_mean.mean()) / z_mean.std().clamp_min(1e-8)
    raw_mean = sum(raw_list) / len(raw_list)
    lift_mean = sum(lift_list) / len(lift_list)
    baseline_mean = sum(base_list) / len(base_list)

    return {
        "z_scores": final_z,
        "raw_scores": raw_mean,
        "lifts": lift_mean,
        "baseline_raw": baseline_mean,
        "raw_std": float(raw_mean.std().item()),
        "mu_slices": torch.stack(mu_list, dim=0),
    }


def _probe_single_slices_against_baseline(layers, vec_slices_cpu, mu_slices, baseline_raw, ref_raw_scores, device):
    """Measure actual activation lift and Z-score of a [1, K, d] prompt representation."""
    if not layers or vec_slices_cpu is None:
        return None, None
    K = vec_slices_cpu.shape[1]
    slice_raws = []

    with torch.no_grad():
        for k in range(K):
            x = vec_slices_cpu[:, k, :].to(device=device, dtype=torch.float32)
            mu_k = mu_slices[k:k + 1].to(device=device, dtype=torch.float32)
            xc = x - mu_k
            xn = torch.linalg.norm(x, dim=-1).clamp_min(1e-8)
            xcn = torch.linalg.norm(xc, dim=-1).clamp_min(1e-8)

            total_w = 0.0
            raw_sum = 0.0
            for layer in layers:
                w = ROLE_WEIGHTS.get(layer["role"], 0.5) * max(layer["rms"], 1e-6)
                rg, _ = _score_single_layer(layer, x, xn, xc, xcn)
                raw_sum += float(rg[0].item()) * w
                total_w += w
            if total_w > 0:
                slice_raws.append(raw_sum / total_w)

    if not slice_raws:
        return None, None

    prompt_raw = sum(slice_raws) / len(slice_raws)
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

    for item in static_winners:
        if item["z"] >= 3.5 and _is_clean_word(item["token"]):
            tok = item["token"].strip()
            if tok.lower() not in {t.lower() for t in triggers}:
                triggers.append(tok)
            if len(triggers) >= 3:
                break

    if not triggers and not contextual_ranked:
        return "", eff_style

    by_cat = collections.defaultdict(list)
    for item in contextual_ranked:
        if item["z"] >= 0.85:
            by_cat[item["category"]].append(item["concept"])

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
        return ", ".join(final_tags), eff_style

    parts = []
    lead_style = " ".join(style[:2]) if style else ""
    lead_subj = ", ".join(subj[:2]) if subj else ""

    if triggers:
        trig_str = ", ".join(triggers)
        if lead_style and lead_subj:
            parts.append(f"{trig_str}, a {lead_style} depiction of {lead_subj}")
        elif lead_subj:
            parts.append(f"{trig_str}, {lead_subj}")
        elif lead_style:
            parts.append(f"{trig_str}, {lead_style} style")
        else:
            parts.append(trig_str)
    else:
        if lead_style and lead_subj:
            parts.append(f"A {lead_style} depiction of {lead_subj}")
        elif lead_subj:
            parts.append(f"A detailed depiction of {lead_subj}")
        elif lead_style:
            parts.append(f"A {lead_style} composition")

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
        """Pick layers matching input dim, preferring direct text-receiving and earliest DiT layers."""
        matching = [
            l for l in layers
            if l["in_dim"] == dim and (not exclude_te or l["role"] not in ("token_embed", "text_encoder_early", "text_encoder_deep"))
        ]
        if not matching:
            return [], False

        direct_roles = {"cross_attn_text", "dit_text_input"}
        direct_layers = [l for l in matching if l["role"] in direct_roles]
        if direct_layers:
            return direct_layers, False

        early_roles = {"dit_block0", "dit_joint_early"}
        early_layers = [l for l in matching if l["role"] in early_roles]
        if early_layers:
            return early_layers, False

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
            embed_layers = [l for l in layers if l["role"] == "token_embed"]
            if embed_layers:
                direct_embed_results = _scan_direct_token_embeddings(embed_layers, tokenizers, top_k)
                for res in direct_embed_results:
                    static_winners_flat.extend(res["items"][:5])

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

        # 4. Stage 2: Contextual Concept & Vocabulary Probe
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
        active_split_k = 1
        active_proj_mod = None
        used_pooled_branch = False

        if probe_mode != "metadata_only" and clip is not None:
            try:
                probe_bank = _build_or_load_probe_bank(clip, tokenizers, probe_mode, use_disk_cache)
                contextual_meta["cache_hit"] = probe_bank["cache_hit"]
                contextual_meta["cond_dim"] = probe_bank["cond_dim"]

                cond_mat = probe_bank["cond"]
                pooled_mat = probe_bank["pooled"]
                cond_dim = probe_bank["cond_dim"]

                non_te_dims = {
                    l["in_dim"] for l in layers
                    if l["role"] not in ("token_embed", "text_encoder_early", "text_encoder_deep")
                }

                X_slices = None
                proj_debug = []

                # 4A: Direct match (SD1.5/SDXL attn2, direct txt_in/cap_embedder LoRAs)
                active_ctx_layers, deep_fb = self._select_best_layers_for_dim(layers, cond_dim, exclude_te=True)
                if active_ctx_layers:
                    X_slices, _ = _prepare_probe_slices(cond_mat, 1, None, compute_device)
                    contextual_meta["deep_fallback"] = deep_fb

                # 4B: Multi-layer concatenated LLM hidden states (e.g., Krea 2: 17920 = 7 x 2560 -> txtfusion)
                if X_slices is None:
                    div_candidates = []
                    for d in sorted(non_te_dims, reverse=True):
                        if d >= 512 and cond_dim > d and cond_dim % d == 0:
                            k_split = cond_dim // d
                            if 2 <= k_split <= 32:
                                cand_layers, cand_deep_fb = self._select_best_layers_for_dim(layers, d, exclude_te=True)
                                if cand_layers:
                                    div_candidates.append((0 if not cand_deep_fb else 1, -d, k_split, cand_layers, cand_deep_fb))
                    if div_candidates:
                        div_candidates.sort()
                        _, _, k_split, cand_layers, cand_deep_fb = div_candidates[0]
                        X_slices, _ = _prepare_probe_slices(cond_mat, k_split, None, compute_device)
                        active_ctx_layers = cand_layers
                        active_split_k = k_split
                        contextual_meta["projector"] = f"multi-layer split {cond_dim} -> {k_split}x{cond_dim // k_split}"
                        contextual_meta["deep_fallback"] = cand_deep_fb

                # 4C: Route through base model's text projector (ZIT cap_embedder, FLUX txt_in, Krea 2 txtfusion.projector)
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

                # 4D: Pooled CLIP output (e.g. vector_in / y_embedder)
                if X_slices is None and pooled_mat is not None:
                    active_ctx_layers, deep_fb = self._select_best_layers_for_dim(layers, pooled_mat.shape[1], exclude_te=True)
                    if active_ctx_layers:
                        X_slices, _ = _prepare_probe_slices(pooled_mat, 1, None, compute_device)
                        used_pooled_branch = True
                        contextual_meta["projector"] = "pooled_output"
                        contextual_meta["deep_fallback"] = deep_fb

                # 4E: Fallback if LoRA only modifies Text Encoder layers matching cond_dim
                if X_slices is None:
                    te_match = [l for l in layers if l["in_dim"] == cond_dim]
                    if te_match:
                        active_ctx_layers = te_match
                        X_slices, _ = _prepare_probe_slices(cond_mat, 1, None, compute_device)
                        contextual_meta["projector"] = "text_encoder_direct"

                if X_slices is not None and active_ctx_layers:
                    ctx_probe_out = _probe_subspace_multislice(active_ctx_layers, X_slices, compute_device)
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

                        custom_list = [w.strip() for w in re.split(r"[,\n;]+", custom_probe_words or "") if w.strip()]
                        if custom_list:
                            for cand in custom_list:
                                try:
                                    c, p, toks = _encode_clip_single(clip, f"{probe_bank['template_prefix']}{cand}")
                                    vec_2d = (
                                        p.reshape(1, -1).float().cpu()
                                        if (used_pooled_branch and isinstance(p, torch.Tensor))
                                        else _extract_concept_vector(c, toks, probe_bank["prefix_ids"]).unsqueeze(0)
                                    )
                                    c_slices, _ = _prepare_probe_slices(vec_2d, active_split_k, active_proj_mod, compute_device)
                                    if c_slices is not None:
                                        c_lift, c_z = _probe_single_slices_against_baseline(
                                            active_ctx_layers, c_slices, ctx_probe_out["mu_slices"],
                                            ctx_probe_out["baseline_raw"], ctx_probe_out["raw_scores"], compute_device
                                        )
                                        if c_lift is not None:
                                            custom_ranked.append({"candidate": cand, "z": c_z, "lift": c_lift})
                                except Exception:
                                    pass
                            custom_ranked.sort(key=lambda x: x["z"], reverse=True)
                else:
                    contextual_meta["status"] = "dim_mismatch"
                    diagnostics.append(
                        f"Dimension mismatch: CLIP output dim={cond_dim}, while LoRA diffusion layers "
                        f"expect in_dim in {sorted(non_te_dims)[:6]}."
                    )
                    if model is None:
                        diagnostics.append(
                            "MODEL pin is not connected. Connect the base MODEL so the node can route embeddings "
                            "through the model's text projector (cap_embedder / txt_in / txtfusion.projector)."
                        )
                    else:
                        diagnostics.extend(proj_debug)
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
        ):
            try:
                c, p, toks = _encode_clip_single(clip, suggested_prompt)
                if used_pooled_branch and isinstance(p, torch.Tensor):
                    p_vec_2d = p.reshape(1, -1).float().cpu()
                else:
                    p_vec_2d = _extract_concept_vector(c, toks, probe_bank["empty_ids"]).unsqueeze(0)
                p_slices, _ = _prepare_probe_slices(p_vec_2d, active_split_k, active_proj_mod, compute_device)
                if p_slices is not None:
                    verify_lift, verify_z = _probe_single_slices_against_baseline(
                        active_ctx_layers,
                        p_slices,
                        ctx_probe_out["mu_slices"],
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
        lines.append(f"Probe Mode:    {probe_mode} | Cache: {cache_str} ({CACHE_VERSION}) | Time: {elapsed:.3f} s")

        if layers:
            lines.append("")
            lines.append("--- LoRA Layer Breakdown ---")
            for role in (
                "token_embed", "text_encoder_early", "text_encoder_deep",
                "cross_attn_text", "dit_text_input", "dit_block0", "dit_joint_early", "diffusion_deep",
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
        if suggested_prompt:
            lines.append(f"  Style: {eff_style} | Source: {prompt_source}")
            if verify_lift is not None:
                lines.append(f"  Verified Activation Lift: {verify_lift:.2f}x over neutral baseline (Z={verify_z:+.2f})")
            lines.append(f"  >>> {suggested_prompt}")
        else:
            lines.append("  (No prompt synthesized — see Diagnostics below)")

        if diagnostics:
            lines.append("")
            lines.append("--- Diagnostics & Warnings ---")
            for d in diagnostics:
                lines.append(f"  - {d}")

        log_text = "\n".join(lines)
        print("\n" + log_text + "\n")
        return (suggested_prompt, log_text)