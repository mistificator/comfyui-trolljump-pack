import folder_paths
import comfy.utils
import torch

class LoRA_Stack_Loader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "lora_stack": ("LORA_STACK",),
                "index": ("INT", {"default": 0, "min": 0, "max": 99, "step": 1}),
            }
        }

    RETURN_TYPES = ("LORA_MODEL", "STRING")
    RETURN_NAMES = ("lora", "lora_name")
    FUNCTION = "unpack_stack"
    CATEGORY = "advanced/loaders/Trolljump"

    def unpack_stack(self, lora_stack, index):
        if not lora_stack or index >= len(lora_stack):
            return ({}, "")

        lora_name, model_str, clip_str = lora_stack[index]
        
        lora_path = folder_paths.get_full_path("loras", lora_name)
        if not lora_path:
            return ({}, lora_name)

        raw_data = comfy.utils.load_torch_file(lora_path, safe_load=True)
        
        scaled_data = {}
        for k, v in raw_data.items():
            if isinstance(v, torch.Tensor) and ('lora_up' in k or 'lora_B' in k):
                scaled_data[k] = v * model_str
            elif isinstance(v, torch.Tensor):
                scaled_data[k] = v.clone()
            else:
                scaled_data[k] = v

        return (scaled_data, lora_name)
        