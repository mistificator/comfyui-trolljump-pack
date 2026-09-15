import torch

class Make_Contiguous:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "lora": ("LORA_MODEL",),
            }
        }

    RETURN_TYPES = ("LORA_MODEL",)
    RETURN_NAMES = ("lora",)
    FUNCTION = "make_contiguous"
    CATEGORY = "advanced/loaders/Trolljump"

    def make_contiguous(self, lora):
        # Protection against empty input
        if not lora:
            return ({},)

        contiguous_lora = {}
        
        # Iterate through all dictionary items and pack tensors continuously in memory
        for k, v in lora.items():
            if isinstance(v, torch.Tensor):
                contiguous_lora[k] = v.contiguous()
            else:
                contiguous_lora[k] = v

        return (contiguous_lora,)