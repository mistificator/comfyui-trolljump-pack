from .lora_block_switch import LoRA_Block_Switch, Model_Block_Info, Model_Keymap_Info
from .zit_equalizer import ZITLoraEqualizer

NODE_CLASS_MAPPINGS = {
    "LoRA_Block_Switch":    LoRA_Block_Switch,
    "Model_Block_Info":     Model_Block_Info,
    "Model_Keymap_Info":    Model_Keymap_Info,
    "ZITLoraEqualizer":     ZITLoraEqualizer
}


NODE_DISPLAY_NAME_MAPPINGS = {
    "LoRA_Block_Switch":    "Trolljump LoRA Block Switch",
    "Model_Block_Info":     "Trolljump Model Block Info",
    "Model_Keymap_Info":    "Trolljump Model Keymap Info",
    "ZITLoraEqualizer":     "Trolljump ZIT LoRA Equalizer",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]