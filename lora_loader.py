import folder_paths
import comfy.utils

class LoRA_Loader:
    @classmethod
    def INPUT_TYPES(s):
        loras = folder_paths.get_filename_list("loras")
        
        if not loras:
            loras = ["None"]
            
        return {
            "required": {
                "lora_name": (loras,),
            }
        }

    RETURN_TYPES = ("LORA_MODEL",)
    RETURN_NAMES = ("lora",)
    FUNCTION = "load_lora"
    CATEGORY = "advanced/loaders/Trolljump"

    def load_lora(self, lora_name):
        if not lora_name or lora_name == "None":
            return ({},)

        lora_path = folder_paths.get_full_path("loras", lora_name)
        if lora_path is None:
            print(f"[LoRA Loader] Warning: File '{lora_name}' not found.")
            return ({},)

        lora_data = comfy.utils.load_torch_file(lora_path, safe_load=True)

        return (lora_data,)