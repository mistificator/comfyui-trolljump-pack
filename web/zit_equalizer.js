import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "ZIT.LoRAEqualizer",
    async nodeCreated(node) {
        if (node.comfyClass !== "ZITLoraEqualizer") return;

        const presetWidget = node.widgets.find(w => w.name === "preset");
        if (!presetWidget) return;

        // Поиск всех 30 слайдеров слоев
        const layerWidgets = [];
        for (let i = 0; i < 30; i++) {
            const prefix = `layer_${String(i).padStart(2, "0")}`;
            const widget = node.widgets.find(w => w.name.startsWith(prefix));
            if (widget) {
                layerWidgets.push({ index: i, widget });
            }
        }

        // Переключение значений слайдеров при смене пресета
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

        // Если пользователь двигает слайдер вручную — сбрасываем пресет на "Custom"
        layerWidgets.forEach(item => {
            const origSliderCallback = item.widget.callback;
            item.widget.callback = function (value) {
                if (origSliderCallback) origSliderCallback.apply(this, arguments);
                if (presetWidget.value !== "Custom") {
                    presetWidget.value = "Custom";
                }
                node.setDirtyCanvas(true, true);
            };
        });
    }
});