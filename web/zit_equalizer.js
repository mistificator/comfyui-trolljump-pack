import { app } from "../../scripts/app.js";

// Helper function to snap values to multiples of 0.5
function snapToHalf(value, margin = 0.031) {
    const target = Math.round(value * 2.0) / 2.0;
    if (Math.abs(value - target) <= margin) {
        return target;
    }
    return value;
}

app.registerExtension({
    name: "ZIT.LoRAEqualizer",
    async nodeCreated(node) {
        if (node.comfyClass !== "ZITLoraEqualizer") return;

        const presetWidget = node.widgets.find(w => w.name === "preset");
        if (!presetWidget) return;

        // Find all 30 layer sliders
        const layerWidgets = [];
        for (let i = 0; i < 30; i++) {
            const name = `layer_${String(i).padStart(2, "0")}`;
            const widget = node.widgets.find(w => w.name === name);
            if (widget) {
                layerWidgets.push({ index: i, widget });
            }
        }

        // Update slider values when the preset is changed
        const origPresetCallback = presetWidget.callback;
        presetWidget.callback = function (value) {
            if (origPresetCallback) origPresetCallback.apply(this, arguments);

            if (value === "All On") {
                layerWidgets.forEach(item => { item.widget.value = 1.0; });
            } else if (value === "All Off") {
                layerWidgets.forEach(item => { item.widget.value = 0.0; });
            } else if (value === "Face") {
                layerWidgets.forEach(item => {
                    item.widget.value = (item.index >= 19 && item.index <= 24) ? 1.0 : 0.0;
                });
            }
            node.setDirtyCanvas(true, true);
        };

        // If the user manually moves a layer slider
        layerWidgets.forEach(item => {
            const origSliderCallback = item.widget.callback;
            item.widget.callback = function (value) {
                const snappedValue = snapToHalf(value);
                
                // If snapping occurred, force update the UI widget value
                if (snappedValue !== value) {
                    value = snappedValue;
                    this.value = snappedValue;
                }

                if (origSliderCallback) origSliderCallback.apply(this, [value]);
                
                // Switch preset to "Custom" if it's not already
                if (presetWidget.value !== "Custom") {
                    presetWidget.value = "Custom";
                }
                node.setDirtyCanvas(true, true);
            };
        });

        // Add the same visual snapping to the master strength slider
        const strengthWidget = node.widgets.find(w => w.name === "strength_model");
        if (strengthWidget) {
            const origStrengthCallback = strengthWidget.callback;
            strengthWidget.callback = function (value) {
                const snappedValue = snapToHalf(value);
                
                if (snappedValue !== value) {
                    value = snappedValue;
                    this.value = snappedValue;
                }

                if (origStrengthCallback) origStrengthCallback.apply(this, [value]);
                node.setDirtyCanvas(true, true);
            };
        }
    }
});