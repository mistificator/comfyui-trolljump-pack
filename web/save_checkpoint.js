import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "Trolljump.SaveCheckpoint",
    async nodeCreated(node) {
        if (node.comfyClass !== "Save_Checkpoint") return;

        const modeWidget = node.widgets.find(w => w.name === "save_mode");
        const pathWidget = node.widgets.find(w => w.name === "save_path");

        if (!modeWidget || !pathWidget) return;

        // Intercept mode changes and update the path dynamically
        const origModeCallback = modeWidget.callback;
        modeWidget.callback = function (value) {
            if (origModeCallback) origModeCallback.apply(this, arguments);

            if (value === "Checkpoint") {
                pathWidget.value = "checkpoints";
            } else if (value === "Diffusion only") {
                pathWidget.value = "unet";
            } else if (value === "CLIP only") {
                pathWidget.value = "clip";
            } else if (value === "VAE only") {
                pathWidget.value = "vae";
            }
            
            node.setDirtyCanvas(true, true);
        };
    }
});
