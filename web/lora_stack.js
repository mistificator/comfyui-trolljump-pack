import { app } from "../../scripts/app.js";

const MAX_LORAS = 20;

function setWidgetVisible(widget, visible) {
    if (!widget) return;

    const hide = !visible;
    widget.hidden = hide;
    widget.options = widget.options || {};
    widget.options.hidden = hide;

    // Preserve and toggle LiteGraph vertical size calculation
    if (hide) {
        if (widget.__tjOrigComputeSize === undefined) {
            widget.__tjOrigComputeSize = widget.computeSize ?? null;
        }
        widget.computeSize = () => [0, -4];
    } else if (widget.__tjOrigComputeSize !== undefined) {
        if (widget.__tjOrigComputeSize) {
            widget.computeSize = widget.__tjOrigComputeSize;
        } else {
            delete widget.computeSize;
        }
    }

    // Hide attached DOM elements if rendered via DOM widgets
    for (const key of ["element", "inputEl"]) {
        const el = widget[key];
        if (el?.style) {
            el.style.display = hide ? "none" : "";
        }
    }
}

app.registerExtension({
    name: "Trolljump.LoRAStack",
    async nodeCreated(node) {
        if (node.comfyClass !== "LoRA_Stack") return;
        if (!node.widgets) return;

        const numWidget = node.widgets.find(w => w.name === "num_loras");
        if (!numWidget) return;

        // Collect all LoRA slot widget triplets and enforce 2-decimal formatting
        const slots = [];
        for (let i = 1; i <= MAX_LORAS; i++) {
            const onWidget = node.widgets.find(w => w.name === `lora_on_${i}`);
            const nameWidget = node.widgets.find(w => w.name === `lora_name_${i}`);
            const weightWidget = node.widgets.find(w => w.name === `lora_weight_${i}`);

            if (weightWidget) {
                weightWidget.options = weightWidget.options || {};
                weightWidget.options.precision = 2;
                weightWidget.options.round = 0.01;

                // Clean floating-point noise on step changes (e.g. 0.30000000000000004 -> 0.30)
                const origWeightCallback = weightWidget.callback;
                weightWidget.callback = function (value) {
                    const num = Number(value);
                    if (!Number.isNaN(num)) {
                        const rounded = Math.round(num * 100) / 100;
                        if (rounded !== value) {
                            value = rounded;
                            this.value = rounded;
                        }
                    }
                    if (origWeightCallback) {
                        origWeightCallback.apply(this, [value]);
                    }
                };
            }

            if (onWidget && nameWidget && weightWidget) {
                slots.push({ index: i, onWidget, nameWidget, weightWidget });
            }
        }

        const updateVisibility = (count) => {
            const n = Math.max(0, Math.min(MAX_LORAS, Math.round(Number(count) || 0)));

            for (const slot of slots) {
                const visible = slot.index <= n;
                setWidgetVisible(slot.onWidget, visible);
                setWidgetVisible(slot.nameWidget, visible);
                setWidgetVisible(slot.weightWidget, visible);
            }

            // Resize node vertically while preserving user-defined width
            const computed = node.computeSize();
            const currentWidth = node.size ? node.size[0] : computed[0];
            node.setSize([Math.max(currentWidth, computed[0]), computed[1]]);
            node.setDirtyCanvas(true, true);
        };

        // React to num_loras changes in the UI
        const origNumCallback = numWidget.callback;
        numWidget.callback = function (value) {
            if (origNumCallback) origNumCallback.apply(this, arguments);
            updateVisibility(value);
        };

        // Re-apply visibility after loading a saved workflow JSON
        const origOnConfigure = node.onConfigure;
        node.onConfigure = function (info) {
            if (origOnConfigure) origOnConfigure.apply(this, arguments);
            requestAnimationFrame(() => updateVisibility(numWidget.value));
        };

        // Initial visibility setup for newly added nodes
        updateVisibility(numWidget.value);
    },
});
