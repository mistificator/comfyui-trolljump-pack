import folder_paths

MAX_LORAS = 20


class LoRA_Stack:
    @classmethod
    def INPUT_TYPES(s):
        loras = ["None"] + folder_paths.get_filename_list("loras")

        required = {
            "num_loras": (
                "INT",
                {"default": 3, "min": 0, "max": MAX_LORAS, "step": 1},
            ),
        }

        for i in range(1, MAX_LORAS + 1):
            required[f"lora_on_{i}"] = (
                "BOOLEAN",
                {"default": True, "label_on": "On", "label_off": "Off"},
            )
            required[f"lora_name_{i}"] = (loras,)
            required[f"lora_weight_{i}"] = (
                "FLOAT",
                {
                    "default": 1.0,
                    "min": -10.0,
                    "max": 10.0,
                    "step": 0.1,
                    "round": 0.01,
                    "display": "number",
                },
            )

        return {
            "required": required,
            "optional": {
                "lora_stack": ("LORA_STACK",),
            },
        }

    RETURN_TYPES = ("LORA_STACK",)
    RETURN_NAMES = ("lora_stack",)
    FUNCTION = "build_stack"
    CATEGORY = "advanced/loaders/Trolljump"

    def build_stack(self, num_loras, lora_stack=None, **kwargs):
        # Copy incoming stack to avoid mutating upstream data
        stack = list(lora_stack) if lora_stack is not None else []

        count = max(0, min(MAX_LORAS, int(num_loras)))

        for i in range(1, count + 1):
            if not kwargs.get(f"lora_on_{i}", True):
                continue

            lora_name = kwargs.get(f"lora_name_{i}", "None")
            if not lora_name or lora_name == "None":
                continue

            weight = round(float(kwargs.get(f"lora_weight_{i}", 1.0)), 2)
            # Standard 3-tuple format: (lora_name, model_strength, clip_strength)
            stack.append((lora_name, weight, weight))

        return (stack,)
