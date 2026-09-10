import { app } from "../../scripts/app.js";

function snapToHalf(value, margin = 0.031) {
    const target = Math.round(value * 2.0) / 2.0;
    if (Math.abs(value - target) <= margin) {
        return target;
    }
    return value;
}

app.registerExtension({
    name: "ZIT.LoRAMixer",
    async nodeCreated(node) {
        if (node.comfyClass !== "ZIT_LoRA_Mixer") return;

        const presetWidget = node.widgets.find(w => w.name === "preset");
        if (!presetWidget) return;

        const layerWidgets = [];
        for (let i = 0; i < 30; i++) {
            const name = `layer_${String(i).padStart(2, "0")}`;
            const widget = node.widgets.find(w => w.name === name);
            if (widget) {
                layerWidgets.push({ index: i, widget });
            }
        }

        const origPresetCallback = presetWidget.callback;
        presetWidget.callback = function (value) {
            if (origPresetCallback) origPresetCallback.apply(this, arguments);

            if (value === "All to 1") {
                layerWidgets.forEach(item => { item.widget.value = 1.0; });
            } else if (value === "All to 2") {
                layerWidgets.forEach(item => { item.widget.value = 2.0; });
            } else if (value === "Average") {
                layerWidgets.forEach(item => { item.widget.value = 1.5; });
            } else if (value === "Interleave 1-2") {
                layerWidgets.forEach(item => { item.widget.value = (item.index % 2 === 0) ? 1.0 : 2.0; });
            } else if (value === "Interleave 2-1") {
                layerWidgets.forEach(item => { item.widget.value = (item.index % 2 === 0) ? 2.0 : 1.0; });
            }
            node.setDirtyCanvas(true, true);
        };

        layerWidgets.forEach(item => {
            const origSliderCallback = item.widget.callback;
            item.widget.callback = function (value) {
                const snappedValue = snapToHalf(value);
                
                if (snappedValue !== value) {
                    value = snappedValue;
                    this.value = snappedValue;
                }

                if (origSliderCallback) origSliderCallback.apply(this, [value]);
                
                if (presetWidget.value !== "Custom") {
                    presetWidget.value = "Custom";
                }
                node.setDirtyCanvas(true, true);
            };
        });
    }
});