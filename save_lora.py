import os
import torch
import folder_paths
import comfy.utils

class Save_LoRA:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "lora": ("LORA_MODEL",),
                # Changed default value to demonstrate the folder structure
                "filename_prefix": ("STRING", {"default": "loras/trolljump_lora"}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "advanced/savers/Trolljump"

    def save(self, lora, filename_prefix):
        # 1. Split the input path into directory and filename
        prefix_dir, prefix_file = os.path.split(filename_prefix)
        
        # If the user entered just a name (no folder), default to "loras"
        if not prefix_dir:
            prefix_dir = "loras"
            
        # 2. Determine the full path (using the models folder, as with checkpoints)
        if os.path.isabs(prefix_dir):
            full_output_dir = prefix_dir
        else:
            full_output_dir = os.path.join(folder_paths.models_dir, prefix_dir)
            
        # 3. CRITICAL FIX: Create all missing directories along the path
        os.makedirs(full_output_dir, exist_ok=True)

        # Protection in case the prefix ends with a slash (empty filename)
        if not prefix_file:
            prefix_file = "trolljump_lora"

        # 4. Auto-increment logic to prevent overwriting existing files
        counter = 1
        while True:
            file_name = f"{prefix_file}_{counter:05d}.safetensors"
            output_path = os.path.join(full_output_dir, file_name)
            if not os.path.exists(output_path):
                break
            counter += 1

        # 5. Pack tensors continuously in memory (fixes the 'non contiguous' error)
        contiguous_lora = {}
        for k, v in lora.items():
            if isinstance(v, torch.Tensor):
                contiguous_lora[k] = v.contiguous()
            else:
                contiguous_lora[k] = v

        # 6. Save the file using ComfyUI's native torch saver
        comfy.utils.save_torch_file(contiguous_lora, output_path, metadata=None)
        
        print(f"[Trolljump] Successfully saved LoRA to: {output_path}")

        return {}