import torch
import sys
import collections
import folder_paths
import comfy.utils
import comfy.model_management
import comfy.lora

class Cumulative_Patch:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "rank_mode": (["optimal", "maximum"], {"default": "optimal"}),
                "target_rank": ("INT", {"default": 32, "min": 1, "max": 1024, "step": 1}),
            },
            "optional": {
                "model": ("MODEL",),
                "lora_stack": ("LORA_STACK",),
            }
        }

    RETURN_TYPES = ("LORA_MODEL",)
    RETURN_NAMES = ("lora",)
    FUNCTION = "extract_cumulative_patch"
    CATEGORY = "advanced/loaders/Trolljump"

    def parse_raw_lora(self, lora_data):
        """
        Universally parses a raw LoRA state_dict into ComfyUI-like 6-tuples 
        without needing a target model or key_map.
        """
        suffixes = [".lora_up.weight", ".lora_down.weight", ".alpha", 
                    ".lora_A.weight", ".lora_B.weight", ".lora_mid.weight", 
                    ".dora_scale", ".diff"]
        
        base_keys = set()
        for k in lora_data.keys():
            for s in suffixes:
                if k.endswith(s):
                    base_keys.add(k[:-len(s)])
                    break
        
        parsed_patches = {}
        for base_k in base_keys:
            # CORRECT MAPPING:
            # lora_up is the OUT projection -> lora_B in PEFT format
            # lora_down is the IN projection -> lora_A in PEFT format
            up = lora_data.get(base_k + ".lora_up.weight", lora_data.get(base_k + ".lora_B.weight"))
            down = lora_data.get(base_k + ".lora_down.weight", lora_data.get(base_k + ".lora_A.weight"))
            alpha = lora_data.get(base_k + ".alpha")
            mid = lora_data.get(base_k + ".lora_mid.weight")
            dora = lora_data.get(base_k + ".dora_scale")
            diff = lora_data.get(base_k + ".diff")
            
            # Pack exactly how our math block expects it
            if diff is not None:
                parsed_patches[base_k + ".weight"] = (diff,)
            elif up is not None and down is not None:
                parsed_patches[base_k + ".weight"] = (up, down, alpha, mid, dora, None)
                
        return parsed_patches

    def extract_cumulative_patch(self, rank_mode, target_rank, model=None, lora_stack=None):
        # 1. Create a unified dictionary for all patch instructions
        unified_patches = collections.defaultdict(list)
        
        # Add patches from the connected model
        if model is not None and hasattr(model, "patches") and model.patches:
            for k, v in model.patches.items():
                unified_patches[k].extend(v)
                
        # Parse and add patches from LORA_STACK
        if lora_stack is not None:
            # Map keys properly if a model is present
            key_map = {}
            if model is not None:
                key_map = comfy.lora.model_lora_keys_unet(model.model, key_map)
                
            for lora_info in lora_stack:
                # Extract stack data (name, model_strength, clip_strength)
                if len(lora_info) == 3:
                    lora_name, model_strength, clip_strength = lora_info
                else:
                    lora_name = lora_info[0]
                    model_strength = lora_info[1]
                    clip_strength = lora_info[2] if len(lora_info) > 2 else model_strength
                    
                lora_path = folder_paths.get_full_path("loras", lora_name)
                if lora_path is None:
                    print(f"[Trolljump] Warning: LoRA '{lora_name}' not found. Skipping.")
                    continue
                    
                lora_data = comfy.utils.load_torch_file(lora_path, safe_load=True)
                
                if model is not None:
                    # Use native loader if we have a model to map against
                    loaded_patches = comfy.lora.load_lora(lora_data, key_map)
                else:
                    # Bypass ComfyUI's strict mapping completely
                    loaded_patches = self.parse_raw_lora(lora_data)
                
                for k, patch_weights in loaded_patches.items():
                    # Apply appropriate strength based on layer type
                    is_clip = any(x in k.lower() for x in ["clip", "cond_stage", "text_encoder"])
                    strength = clip_strength if is_clip else model_strength
                    
                    # Add to our unified dict in the standard ComfyUI format
                    unified_patches[k].append((strength, patch_weights, 1.0))
                    
        # 2. Protection: Check if we gathered any patches
        if not unified_patches:
            print("[Trolljump] No patches found in MODEL or LORA_STACK. Returning empty LoRA.")
            return ({},)
            
        # 3. Get target devices for computation (GPU) and storage (CPU)
        compute_device = comfy.model_management.get_torch_device()
        offload_device = torch.device("cpu")
        
        total_layers = len(unified_patches)
        print(f"[Trolljump] Extracting cumulative patch from {total_layers} unified layers using {compute_device}...")
        
        # Initialize ComfyUI UI progress bar
        pbar = comfy.utils.ProgressBar(total_layers)
        
        success_count = 0
        fail_count = 0
        skipped_count = 0
        lora_out = {}
        
        # 4. Iterate through all unified layers
        for idx, (key, patch_list) in enumerate(unified_patches.items()):
            
            # --- Console Progress Bar ---
            if idx % max(1, total_layers // 20) == 0 or idx == total_layers - 1:
                pct = int((idx + 1) / total_layers * 100)
                sys.stdout.write(f"\r[Trolljump] SVD Progress: [{('=' * (pct // 5)).ljust(20)}] {pct}% ({idx+1}/{total_layers})")
                sys.stdout.flush()
                
            delta_w = None
            
            # Accumulate all patches hanging on the same layer
            for patch in patch_list:
                # Universal unpacking for ComfyUI's internal patch format
                if len(patch) == 3:
                    strength_patch, patch_data, strength_model = patch
                else:
                    strength_patch = patch[0]
                    patch_data = patch[1]
                    strength_model = patch[2] if len(patch) > 2 else 1.0
                    
                strength = strength_patch * strength_model
                if abs(strength) < 1e-6:
                    skipped_count += 1
                    continue
                    
                # Safely un-nest ComfyUI's modern patch format e.g., ("lora", (up, down))
                if isinstance(patch_data, tuple) and isinstance(patch_data[0], str):
                    patch_weights = patch_data[1]
                else:
                    patch_weights = patch_data
                    
                # Support for modern LoRAAdapter / WeightAdapterBase objects
                if hasattr(patch_weights, "weights") and isinstance(patch_weights.weights, tuple):
                    patch_weights = patch_weights.weights
                    
                w = None
                
                # 5. Dynamic math for any patch format on GPU
                try:
                    if len(patch_weights) == 1:
                        # Diff-LoRA (full rank patch or bias)
                        w = patch_weights[0].to(compute_device)
                        
                    elif len(patch_weights) == 2:
                        # Standard classical LoRA
                        w1 = patch_weights[0].to(compute_device)
                        w0 = patch_weights[1].to(compute_device)
                        w1_f = w1.view(w1.shape[0], -1)
                        w0_f = w0.view(w0.shape[0], -1)
                        w_flat = torch.mm(w1_f, w0_f)
                        w = w_flat.view(w1.shape[0], w0.shape[1], *w0.shape[2:])
                        
                    elif len(patch_weights) == 3:
                        # LoCon (with an intermediate mid-matrix)
                        w1 = patch_weights[0].to(compute_device)
                        w2 = patch_weights[1].to(compute_device)
                        w0 = patch_weights[2].to(compute_device)
                        w1_f = w1.view(w1.shape[0], -1)
                        w0_f = w0.view(w0.shape[0], -1)
                        w2_flat = w2.view(w2.shape[0], w2.shape[1], -1)
                        temp = torch.einsum('rsp,si->rip', w2_flat, w0_f)
                        w_flat = torch.einsum('or,rip->oip', w1_f, temp)
                        w = w_flat.view(w1.shape[0], w0.shape[1], *w2.shape[2:])
                        
                    elif len(patch_weights) >= 6:
                        # LoRAAdapter format: (up, down, alpha, mid, dora_scale, reshape)
                        w1 = patch_weights[0].to(compute_device)
                        w0 = patch_weights[1].to(compute_device)
                        alpha_val = patch_weights[2]
                        w2 = patch_weights[3].to(compute_device) if patch_weights[3] is not None else None
                        
                        w1_f = w1.view(w1.shape[0], -1)
                        w0_f = w0.view(w0.shape[0], -1)
                        
                        if w2 is not None:
                            w2_flat = w2.view(w2.shape[0], w2.shape[1], -1)
                            temp = torch.einsum('rsp,si->rip', w2_flat, w0_f)
                            w_flat = torch.einsum('or,rip->oip', w1_f, temp)
                            w = w_flat.view(w1.shape[0], w0.shape[1], *w2.shape[2:])
                        else:
                            w_flat = torch.mm(w1_f, w0_f)
                            w = w_flat.view(w1.shape[0], w0.shape[1], *w0.shape[2:])
                            
                        # Apply alpha scaling if present
                        if alpha_val is not None:
                            if isinstance(alpha_val, torch.Tensor):
                                alpha_val = alpha_val.float().mean().item() # Safe extraction
                            w = w * (alpha_val / w0.shape[0])
                            
                    else:
                        print(f"[Trolljump] Skipping unknown patch format for key {key} (length {len(patch_weights)})")
                        fail_count += 1
                        continue
                        
                except Exception as e:
                    print(f"[Trolljump] Error calculating math for key {key}: {e}")
                    fail_count += 1
                    continue
                    
                # Cumulative addition on compute_device
                if w is not None:
                    if delta_w is None:
                        delta_w = w * strength
                    else:
                        delta_w += (w * strength).to(delta_w.device, dtype=delta_w.dtype)
                    success_count += 1
                        
            if delta_w is None:
                pbar.update(1)
                continue
                
            # If it's a 1D tensor (diff-lora bias/norm), SVD is impossible. Save it directly to offload device.
            if delta_w.ndim == 1:
                lora_out[key] = delta_w.to(offload_device)
                pbar.update(1)
                continue
                
            # ---------------------------------------------------------
            # 6. OPTIMIZED SVD Decomposition (Randomized SVD)
            # ---------------------------------------------------------
            out_dim = delta_w.shape[0]
            in_dim_flat = delta_w.numel() // out_dim
            matrix = delta_w.view(out_dim, in_dim_flat).float()
            
            max_possible_rank = min(out_dim, in_dim_flat)
            
            # Use Randomized SVD (torch.svd_lowrank) which is exponentially faster for K << N.
            q = min(target_rank + 16, max_possible_rank) if rank_mode == "optimal" else min(target_rank, max_possible_rank)
            
            try:
                # GPU attempt: torch.svd_lowrank returns U, S, V (not Vh)
                U, S, V = torch.svd_lowrank(matrix, q=q)
                Vh = V.t()
            except RuntimeError as e:
                # Seamless CPU fallback for CUDA cusolver errors
                matrix_cpu = matrix.to("cpu")
                U, S, V = torch.svd_lowrank(matrix_cpu, q=q)
                Vh = V.t()
                U, S, Vh = U.to(compute_device), S.to(compute_device), Vh.to(compute_device)
            
            if rank_mode == "optimal":
                # Smart rank: drop singular values less than 1% of the max value
                threshold = S[0] * 0.01
                optimal_rank = (S > threshold).sum().item()
                rank = min(optimal_rank, target_rank, max_possible_rank)
            else:
                rank = min(target_rank, max_possible_rank)
                
            rank = max(1, rank)
            
            # Slice matrices to the final rank
            U_r = U[:, :rank]
            S_r = S[:rank]
            Vh_r = Vh[:rank, :]
            
            sqrt_S = torch.sqrt(S_r)
            up = U_r * sqrt_S.unsqueeze(0)
            down = sqrt_S.unsqueeze(1) * Vh_r
            
            # Restore original dtype
            up = up.to(delta_w.dtype)
            down = down.to(delta_w.dtype)
            
            if delta_w.ndim > 2:
                up = up.view(out_dim, rank, *( [1] * (delta_w.ndim - 2) ))
                down = down.view(rank, delta_w.shape[1], *delta_w.shape[2:])
                
            # 7. Form output keys and offload immediately to RAM to save VRAM
            if key.endswith(".weight"):
                base_key = key[:-7]
            else:
                base_key = key
                
            lora_out[f"{base_key}.lora_up.weight"] = up.to(offload_device)
            lora_out[f"{base_key}.lora_down.weight"] = down.to(offload_device)
            lora_out[f"{base_key}.alpha"] = torch.tensor(rank, dtype=up.dtype, device=offload_device)
            
            pbar.update(1)
            
        print(f"\n\n[Trolljump] Cumulative Extraction Summary: {success_count} patches merged | {fail_count} failed | {skipped_count} skipped.")
        return (lora_out,)