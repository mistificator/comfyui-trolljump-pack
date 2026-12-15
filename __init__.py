from .lora_block_switch     import LoRA_Block_Switch, Model_Block_Info, Model_Keymap_Info
from .krea2_equalizer       import Krea2_LoRA_Equalizer
from .zit_equalizer         import ZIT_LoRA_Equalizer
from .zit_lora_mixer        import ZIT_LoRA_Mixer
from .lora_loader           import LoRA_Loader
from .lora_stack            import LoRA_Stack
from .lora_stack_loader     import LoRA_Stack_Loader
from .save_checkpoint       import Save_Checkpoint
from .cumulative_patch      import Cumulative_Patch
from .make_contiguous       import Make_Contiguous
from .save_lora             import Save_LoRA
from .lora_static_scanner   import LoRA_Static_Scanner
from .heatmap_viewer        import Heatmap_Viewer
from .lora_dynamic_profiler import LoRA_Dynamic_Probe, LoRA_Dynamic_Scanner
from .lora_stack_scanner    import LoRA_Stack_Scanner
from .lora_token_probe      import LoRA_Token_Probe
from .lora_targeted_trainer import LoRA_Targeted_Trainer
from .lora_concept_slider   import LoRA_Concept_Slider
from .model_rope_speed      import Model_RoPE_Speed
from .model_subtract_lora   import Model_Subtract_LoRA

NODE_CLASS_MAPPINGS = {
    "LoRA_Block_Switch":    LoRA_Block_Switch,
    "Model_Block_Info":     Model_Block_Info,
    "Model_Keymap_Info":    Model_Keymap_Info,
    "Krea2_LoRA_Equalizer": Krea2_LoRA_Equalizer,
    "ZIT_LoRA_Equalizer":   ZIT_LoRA_Equalizer,
    "ZIT_LoRA_Mixer":       ZIT_LoRA_Mixer,
    "LoRA_Loader":          LoRA_Loader,
    "LoRA_Stack":           LoRA_Stack,
    "LoRA_Stack_Loader":    LoRA_Stack_Loader,
    "Save_Checkpoint":      Save_Checkpoint,
    "Cumulative_Patch":     Cumulative_Patch,
    "Make_Contiguous":      Make_Contiguous,
    "Save_LoRA":            Save_LoRA,
    "LoRA_Static_Scanner":  LoRA_Static_Scanner,
    "Heatmap_Viewer":       Heatmap_Viewer,
    "LoRA_Dynamic_Probe":   LoRA_Dynamic_Probe,
    "LoRA_Dynamic_Scanner": LoRA_Dynamic_Scanner,
    "LoRA_Stack_Scanner":   LoRA_Stack_Scanner,
    "LoRA_Token_Probe":     LoRA_Token_Probe,
    "LoRA_Targeted_Trainer":LoRA_Targeted_Trainer,
    "LoRA_Concept_Slider":  LoRA_Concept_Slider,
    "Model_RoPE_Speed":     Model_RoPE_Speed,
    "Model_Subtract_LoRA":  Model_Subtract_LoRA,
}


NODE_DISPLAY_NAME_MAPPINGS = {
    "LoRA_Block_Switch":    "Trolljump LoRA Block Switch",
    "Model_Block_Info":     "Trolljump Model Block Info",
    "Model_Keymap_Info":    "Trolljump Model Keymap Info",
    "Krea2_LoRA_Equalizer": "Trolljump Krea 2 LoRA Equalizer",
    "ZIT_LoRA_Equalizer":   "Trolljump ZIT LoRA Equalizer",
    "ZIT_LoRA_Mixer":       "Trolljump ZIT LoRA Mixer",
    "LoRA_Loader":          "Trolljump LoRA Loader",
    "LoRA_Stack":           "Trolljump LoRA Stack",
    "LoRA_Stack_Loader":    "Trolljump LoRA Stack Loader",
    "Save_Checkpoint":      "Trolljump Save Checkpoint",
    "Cumulative_Patch":     "Trolljump Cumulative Patch",
    "Make_Contiguous":      "Trolljump Make Contiguous",
    "Save_LoRA":            "Trolljump Save LoRA",
    "LoRA_Static_Scanner":  "Trolljump LoRA Static Scanner",
    "Heatmap_Viewer":       "Trolljump Heatmap Viewer",
    "LoRA_Dynamic_Probe":   "Trolljump LoRA Dynamic Probe",
    "LoRA_Dynamic_Scanner": "Trolljump LoRA Dynamic Scanner",
    "LoRA_Stack_Scanner":   "Trolljump LoRA Stack Scanner",
    "LoRA_Token_Probe":     "Trolljump LoRA Token Probe",
    "LoRA_Targeted_Trainer":"Trolljump Targeted LoRA Trainer",
    "LoRA_Concept_Slider":  "Trolljump Concept Slider Generator",
    "Model_RoPE_Speed":     "Trolljump Temporal RoPE Speed",
    "Model_Subtract_LoRA": "Trolljump Model Subtract LoRA",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]