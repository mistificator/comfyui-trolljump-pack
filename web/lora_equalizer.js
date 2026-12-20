import { app } from "../../scripts/app.js";

function snapToHalf(value, margin = 0.031) {
    const target = Math.round(value * 2.0) / 2.0;
    if (Math.abs(value - target) <= margin) return target;
    return Math.round(value * 20) / 20;
}

function makeSeqBlocks(prefix, count, group, labelPrefix) {
    const lp = labelPrefix || prefix;
    const width = count <= 100 ? 2 : 3;
    const out = [];
    for (let i = 0; i < count; i++) {
        out.push({
            name: `${prefix}.${i}`,
            label: `${lp}.${String(i).padStart(width, "0")}`,
            group,
            desc: `${group} ${i} of ${count}`,
        });
    }
    return out;
}

function makeFluxBlocks(nDbl, nSgl) {
    const out = [];
    for (let i = 0; i < nDbl; i++) {
        out.push({
            name: `double_blocks.${i}`,
            label: `dbl.${String(i).padStart(2, "0")}`,
            group: "Double Stream",
            desc: `Double Stream (MMDiT) block ${i} of ${nDbl}`,
        });
    }
    for (let i = 0; i < nSgl; i++) {
        out.push({
            name: `single_blocks.${i}`,
            label: `sgl.${String(i).padStart(2, "0")}`,
            group: "Single Stream",
            desc: `Single Stream DiT block ${i} of ${nSgl}`,
        });
    }
    return out;
}

function makeFlux3Blocks(nImg, nRef, nTxt, nSgl) {
    const out = [];
    for (let i = 0; i < nImg; i++) {
        out.push({
            name: `content_mode_blocks.image.${i}`,
            label: `img_m.${String(i).padStart(2, "0")}`,
            group: "Image Mode",
            desc: `Flux.3 Phase 1 image mode block ${i} of ${nImg}`,
        });
    }
    for (let i = 0; i < nRef; i++) {
        out.push({
            name: `content_mode_blocks.image_cond.${i}`,
            label: `ref_m.${String(i).padStart(2, "0")}`,
            group: "Ref Mode",
            desc: `Flux.3 Phase 1 image_cond (reference) mode block ${i} of ${nRef}`,
        });
    }
    for (let i = 0; i < nTxt; i++) {
        out.push({
            name: `txt_mode_blocks.${i}`,
            label: `txt_m.${String(i).padStart(2, "0")}`,
            group: "Text Mode",
            desc: `Flux.3 Phase 1 text mode block ${i} of ${nTxt}`,
        });
    }
    for (let i = 0; i < nSgl; i++) {
        out.push({
            name: `single_blocks.${i}`,
            label: `sgl.${String(i).padStart(2, "0")}`,
            group: "Single Stream",
            desc: `Flux.3 Phase 2 joint single-stream block ${i} of ${nSgl}`,
        });
    }
    return out;
}

function makeUnetBlocks(nIO, label) {
    const out = [];
    for (let i = 0; i < nIO; i++) {
        out.push({
            name: `input_blocks.${i}`,
            label: `IN${String(i).padStart(2, "0")}`,
            group: "UNet Down",
            desc: `${label} input_blocks.${i} (Encoder / Down)`,
        });
    }
    out.push({
        name: "middle_block",
        label: "MID",
        group: "UNet Mid",
        desc: `${label} middle_block (Bottleneck)`,
    });
    for (let i = 0; i < nIO; i++) {
        out.push({
            name: `output_blocks.${i}`,
            label: `OUT${String(i).padStart(2, "0")}`,
            group: "UNet Up",
            desc: `${label} output_blocks.${i} (Decoder / Up)`,
        });
    }
    return out;
}

function withNonBlock(blocks) {
    return [
        ...blocks,
        {
            name: "non_block",
            label: "non_block",
            group: "Other",
            desc: "Non-block tensors (text projections, embeddings, refiners, final layers)",
        },
    ];
}

const ARCH_PRESET_BLOCKS = {
    "Z Image": { arch_id: "z_image", blocks: () => withNonBlock(makeSeqBlocks("layers", 30, "Z Image Block", "layers")) },
    "Krea 2": { arch_id: "krea2", blocks: () => withNonBlock(makeSeqBlocks("blocks", 28, "Krea 2 DiT Block", "blocks")) },
    "MOSS-Image": { arch_id: "moss_image", blocks: () => withNonBlock(makeSeqBlocks("layers", 42, "MOSS-Image Block", "layers")) },
    "Flux.1 Dev": { arch_id: "flux1_dev", blocks: () => withNonBlock(makeFluxBlocks(19, 38)) },
    "Flux.2": { arch_id: "flux2", blocks: () => withNonBlock(makeFluxBlocks(8, 48)) },
    "Flux.2 Klein": { arch_id: "flux2_klein", blocks: () => withNonBlock(makeFluxBlocks(8, 24)) },
    "Flux.3 / Flux.3 Klein": { arch_id: "flux3", blocks: () => withNonBlock(makeFlux3Blocks(5, 5, 5, 28)) },
    "Qwen Image / Edit": { arch_id: "qwen_image", blocks: () => withNonBlock(makeSeqBlocks("transformer_blocks", 60, "Qwen Transformer Block", "tb")) },
    "Qwen Image 2.1": { arch_id: "qwen_image_21", blocks: () => withNonBlock(makeSeqBlocks("transformer_blocks", 32, "Qwen 2.1 Block", "tb")) },
    "SDXL (Pony / Illustrious)": { arch_id: "sdxl", blocks: () => withNonBlock(makeUnetBlocks(9, "SDXL")) },
    "SD 1.5": { arch_id: "sd15", blocks: () => withNonBlock(makeUnetBlocks(12, "SD 1.5")) },
    "MiniMax H3": { arch_id: "minimax_h3", blocks: () => withNonBlock(makeSeqBlocks("blocks", 50, "MiniMax H3 Block", "blocks")) },
    "Wan 2.1 / 2.2": { arch_id: "wan", blocks: () => withNonBlock(makeSeqBlocks("blocks", 40, "Wan Video DiT Block", "blocks")) },
};

function hideBackingWidget(widget) {
    if (!widget) return;
    widget.type = "hidden";
    widget.hidden = true;
    widget.computeSize = () => [0, -4];
    widget.draw = () => {};
    if (widget.inputEl) {
        widget.inputEl.style.display = "none";
    }
}

let sharedTooltip = null;
function getTooltipEl() {
    if (!sharedTooltip || !document.body.contains(sharedTooltip)) {
        sharedTooltip = document.createElement("div");
        Object.assign(sharedTooltip.style, {
            position: "fixed",
            zIndex: "99999",
            pointerEvents: "none",
            display: "none",
            maxWidth: "340px",
            padding: "7px 10px",
            borderRadius: "6px",
            background: "rgba(18, 20, 26, 0.96)",
            border: "1px solid rgba(130, 150, 190, 0.4)",
            color: "#e6edf3",
            fontFamily: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
            fontSize: "11px",
            lineHeight: "1.45",
            boxShadow: "0 6px 18px rgba(0,0,0,0.5)",
            whiteSpace: "pre-wrap",
        });
        document.body.appendChild(sharedTooltip);
    }
    return sharedTooltip;
}

function showTooltip(e, html) {
    const tip = getTooltipEl();
    tip.innerHTML = html;
    tip.style.display = "block";
    const pad = 14;
    const w = tip.offsetWidth || 220;
    const h = tip.offsetHeight || 60;
    let x = e.clientX + pad;
    let y = e.clientY + pad;
    if (x + w > window.innerWidth - 8) x = Math.max(8, e.clientX - w - pad);
    if (y + h > window.innerHeight - 8) y = Math.max(8, e.clientY - h - pad);
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
}

function hideTooltip() {
    if (sharedTooltip) sharedTooltip.style.display = "none";
}

function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

app.registerExtension({
    name: "Trolljump.LoRAEqualizer",
    async nodeCreated(node) {
        if (node.comfyClass !== "LoRA_Equalizer") return;

        const modelTypeWidget = node.widgets?.find(w => w.name === "model_type");
        const presetWidget = node.widgets?.find(w => w.name === "preset");
        const weightsWidget = node.widgets?.find(w => w.name === "block_weights");
        if (!modelTypeWidget || !presetWidget || !weightsWidget) return;

        hideBackingWidget(weightsWidget);

        const MIN = -2.0;
        const MAX = 2.0;
        const RANGE = MAX - MIN;

        const state = {
            arch_id: "auto",
            display_name: "Auto",
            confidence: 0,
            reason: "",
            blocks: [],
            weights: {},
            telemetry: {}, // name -> { count, total_targets, targets }
        };

        let rowEntries = [];
        let lastTapTime = 0;
        let lastTapIdx = -1;

        const paint = {
            active: false,
            pointerId: null,
            onlyNonBlock: false,
            startIndex: -1,
            startVal: 1.0,
            lastIndex: -1,
            lastVal: 1.0,
            lastClientX: 0,
            lastClientY: 0,
            shiftKey: false,
            ctrlKey: false,
            snapshotWeights: null,
            scrollRaf: null,
        };

        const root = document.createElement("div");
        Object.assign(root.style, {
            display: "flex",
            flexDirection: "column",
            width: "100%",
            height: "100%",
            boxSizing: "border-box",
            background: "rgba(18, 20, 26, 0.75)",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: "6px",
            overflow: "hidden",
            fontFamily: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
            fontSize: "11px",
            color: "#d8dee9",
            userSelect: "none",
        });

        const header = document.createElement("div");
        Object.assign(header.style, {
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "6px",
            padding: "5px 8px",
            background: "rgba(30, 34, 44, 0.9)",
            borderBottom: "1px solid rgba(255,255,255,0.08)",
            flexShrink: "0",
        });

        const badge = document.createElement("span");
        Object.assign(badge.style, {
            fontWeight: "600",
            color: "#88c0d0",
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
        });

        const btnBar = document.createElement("div");
        Object.assign(btnBar.style, {
            display: "flex",
            alignItems: "center",
            gap: "4px",
            flexShrink: "0",
        });

        header.appendChild(badge);
        header.appendChild(btnBar);

        const listEl = document.createElement("div");
        Object.assign(listEl.style, {
            flex: "1 1 auto",
            overflowY: "auto",
            overflowX: "hidden",
            padding: "4px 6px",
            display: "flex",
            flexDirection: "column",
            gap: "2px",
        });

        const footer = document.createElement("div");
        Object.assign(footer.style, {
            padding: "3px 8px",
            fontSize: "9.5px",
            color: "#7f849c",
            background: "rgba(24, 27, 36, 0.85)",
            borderTop: "1px solid rgba(255,255,255,0.06)",
            whiteSpace: "nowrap",
            overflow: "hidden",
            textOverflow: "ellipsis",
            flexShrink: "0",
        });
        footer.textContent = "Drag: paint curve · Shift: line · Ctrl: fine · DblClick: 1.0";

        root.appendChild(header);
        root.appendChild(listEl);
        root.appendChild(footer);

        const domWidget = node.addDOMWidget("equalizer_ui", "trolljump_eq", root, {
            serialize: false,
            hideOnZoom: false,
        });
        domWidget.getMinHeight = () => 180;
        domWidget.computeLayoutSize = () => ({ minHeight: 180, minWidth: 260 });

        function syncToBackingWidget(markDirty = true) {
            const payload = {
                arch_id: state.arch_id,
                display_name: state.display_name,
                blocks: state.blocks.map(b => ({
                    name: b.name,
                    label: b.label,
                    group: b.group,
                    desc: b.desc,
                })),
                weights: state.weights,
            };
            weightsWidget.value = JSON.stringify(payload);
            if (markDirty) {
                node.setDirtyCanvas(true, true);
            }
        }

        function presetDefaultValue(preset) {
            if (preset === "All Off") return 0.0;
            if (preset === "All Inversed") return -1.0;
            return 1.0;
        }

        function applyPresetValues(preset) {
            if (preset === "Custom") return;
            const val = presetDefaultValue(preset);
            state.blocks.forEach(b => {
                state.weights[b.name] = val;
            });
        }

        function makeSmallBtn(text, title, onClick) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.textContent = text;
            btn.title = title;
            Object.assign(btn.style, {
                padding: "1px 5px",
                fontSize: "10px",
                lineHeight: "1.4",
                background: "rgba(255,255,255,0.08)",
                color: "#e5e9f0",
                border: "1px solid rgba(255,255,255,0.16)",
                borderRadius: "3px",
                cursor: "pointer",
            });
            btn.addEventListener("pointerdown", e => e.stopPropagation());
            btn.addEventListener("click", e => {
                e.stopPropagation();
                onClick();
            });
            return btn;
        }

        function setCustomAndSync() {
            if (presetWidget.value !== "Custom") {
                presetWidget.value = "Custom";
            }
            syncToBackingWidget(true);
            render();
        }

        function renderToolbar() {
            btnBar.innerHTML = "";
            const mainCount = state.blocks.filter(b => b.name !== "non_block").length;
            const confStr = state.confidence > 0 && modelTypeWidget.value === "Auto"
                ? ` (${Math.round(state.confidence * 100)}%)`
                : "";
            badge.textContent = state.blocks.length
                ? `${state.display_name} · ${mainCount} blk${confStr}`
                : `${state.display_name} · run once or pick model`;
            badge.title = state.reason || state.display_name;

            if (!state.blocks.length) return;

            if (state.arch_id === "z_image") {
                btnBar.appendChild(makeSmallBtn("Face", "Z Image Face preset (layers 19..24 = 1.0, others = 0.0)", () => {
                    state.blocks.forEach(b => {
                        const m = /^layers\.(\d+)$/.exec(b.name);
                        const idx = m ? parseInt(m[1], 10) : -1;
                        state.weights[b.name] = (idx >= 19 && idx <= 24) ? 1.0 : 0.0;
                    });
                    setCustomAndSync();
                }));
            } else if (state.arch_id === "flux1_dev" || state.arch_id === "flux2" || state.arch_id === "flux2_klein") {
                btnBar.appendChild(makeSmallBtn("Dbl", "Only double_blocks = 1.0", () => {
                    state.blocks.forEach(b => {
                        state.weights[b.name] = b.name.startsWith("double_blocks.") ? 1.0 : 0.0;
                    });
                    setCustomAndSync();
                }));
                btnBar.appendChild(makeSmallBtn("Sgl", "Only single_blocks = 1.0", () => {
                    state.blocks.forEach(b => {
                        state.weights[b.name] = b.name.startsWith("single_blocks.") ? 1.0 : 0.0;
                    });
                    setCustomAndSync();
                }));
            } else if (state.arch_id === "flux3") {
                btnBar.appendChild(makeSmallBtn("Mode", "Only Phase 1/3 mode blocks = 1.0", () => {
                    state.blocks.forEach(b => {
                        state.weights[b.name] = b.name.includes("mode_blocks.") ? 1.0 : 0.0;
                    });
                    setCustomAndSync();
                }));
                btnBar.appendChild(makeSmallBtn("Sgl", "Only single_blocks = 1.0", () => {
                    state.blocks.forEach(b => {
                        state.weights[b.name] = b.name.startsWith("single_blocks.") ? 1.0 : 0.0;
                    });
                    setCustomAndSync();
                }));
            } else if (state.arch_id === "sdxl" || state.arch_id === "sd15") {
                btnBar.appendChild(makeSmallBtn("IN", "Only input_blocks = 1.0", () => {
                    state.blocks.forEach(b => {
                        state.weights[b.name] = b.name.startsWith("input_blocks.") ? 1.0 : 0.0;
                    });
                    setCustomAndSync();
                }));
                btnBar.appendChild(makeSmallBtn("MID", "Only middle_block = 1.0", () => {
                    state.blocks.forEach(b => {
                        state.weights[b.name] = b.name === "middle_block" ? 1.0 : 0.0;
                    });
                    setCustomAndSync();
                }));
                btnBar.appendChild(makeSmallBtn("OUT", "Only output_blocks = 1.0", () => {
                    state.blocks.forEach(b => {
                        state.weights[b.name] = b.name.startsWith("output_blocks.") ? 1.0 : 0.0;
                    });
                    setCustomAndSync();
                }));
            }

            btnBar.appendChild(makeSmallBtn("±", "Invert sign of all current weights (w -> -w)", () => {
                state.blocks.forEach(b => {
                    const cur = Number(state.weights[b.name] ?? 1.0);
                    state.weights[b.name] = Math.abs(cur) < 1e-6 ? 0.0 : -cur;
                });
                setCustomAndSync();
            }));
        }

        function barColor(val) {
            if (Math.abs(val) < 1e-6) return "#6b7280";
            if (val < 0) return "#81a1c1";
            if (val <= 1.05) return "#7cb342";
            return "#e5993e";
        }

        function buildBlockTooltipHtml(b, val) {
            const tel = state.telemetry[b.name];
            const valStr = val > 0 ? `+${val.toFixed(2)}` : val.toFixed(2);
            const stateTag = Math.abs(val) < 1e-6 ? "pruned" : (val < 0 ? "inverted" : "active");
            let html = `<b>${escapeHtml(b.name)}</b> <span style="color:#88c0d0">(${escapeHtml(b.group)})</span>`;
            if (b.desc && b.desc !== `${b.group}: ${b.name}`) {
                html += `\n<span style="color:#9aa5b1">${escapeHtml(b.desc)}</span>`;
            }
            html += `\nWeight: <b>${valStr}</b> (${stateTag})`;
            if (tel) {
                if (tel.count > 0) {
                    const extra = tel.total_targets > tel.targets.length
                        ? `, +${tel.total_targets - tel.targets.length} more`
                        : "";
                    html += `\n<span style="color:#a3be8c">LoRA: ${tel.count} tensors (${tel.total_targets} layers)</span>`;
                    if (tel.targets.length) {
                        html += `\n<span style="color:#b8c2cc">${escapeHtml(tel.targets.join(", "))}${extra}</span>`;
                    }
                } else {
                    html += `\n<span style="color:#808896">LoRA: 0 tensors in this block</span>`;
                }
            }
            return html;
        }

        function valueFromClientX(clientX, useSnap) {
            const refEntry = rowEntries[0];
            if (!refEntry) return 1.0;
            const rect = refEntry.track.getBoundingClientRect();
            const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
            const raw = MIN + ratio * RANGE;
            const v = useSnap ? snapToHalf(raw) : Math.round(raw * 100) / 100;
            return Math.max(MIN, Math.min(MAX, v));
        }

        function findRowIndexAtY(clientY, onlyNonBlock) {
            if (!rowEntries.length) return -1;
            if (onlyNonBlock) {
                const nb = rowEntries.findIndex(e => e.isNonBlock);
                return nb >= 0 ? nb : rowEntries.length - 1;
            }
            let bestIdx = -1;
            let bestDist = Infinity;
            for (let i = 0; i < rowEntries.length; i++) {
                if (rowEntries[i].isNonBlock) continue;
                const rect = rowEntries[i].row.getBoundingClientRect();
                const centerY = rect.top + rect.height * 0.5;
                const dist = Math.abs(clientY - centerY);
                if (dist < bestDist) {
                    bestDist = dist;
                    bestIdx = i;
                }
            }
            return bestIdx >= 0 ? bestIdx : 0;
        }

        function applyPaintPoint(clientX, clientY, shiftKey, ctrlKey) {
            if (!paint.active || !rowEntries.length) return;

            const useSnap = !ctrlKey;
            const val = valueFromClientX(clientX, useSnap);
            const targetIdx = findRowIndexAtY(clientY, paint.onlyNonBlock);
            if (targetIdx < 0) return;

            if (presetWidget.value !== "Custom") {
                presetWidget.value = "Custom";
            }

            if (shiftKey && !paint.onlyNonBlock && paint.snapshotWeights) {
                for (let i = 0; i < rowEntries.length; i++) {
                    const entry = rowEntries[i];
                    if (entry.isNonBlock) continue;
                    const orig = paint.snapshotWeights[entry.block.name];
                    if (orig !== undefined) {
                        state.weights[entry.block.name] = orig;
                    }
                }
                const lo = Math.min(paint.startIndex, targetIdx);
                const hi = Math.max(paint.startIndex, targetIdx);
                const deltaIdx = targetIdx - paint.startIndex;
                for (let i = lo; i <= hi; i++) {
                    const entry = rowEntries[i];
                    if (entry.isNonBlock) continue;
                    const t = deltaIdx === 0 ? 1 : (i - paint.startIndex) / deltaIdx;
                    const interp = paint.startVal + (val - paint.startVal) * t;
                    const finalV = Math.max(MIN, Math.min(MAX, Math.round(interp * 100) / 100));
                    state.weights[entry.block.name] = finalV;
                }
                for (let i = 0; i < rowEntries.length; i++) {
                    const entry = rowEntries[i];
                    if (entry.isNonBlock) continue;
                    entry.updateVisual(state.weights[entry.block.name]);
                }
                paint.lastIndex = targetIdx;
                paint.lastVal = val;
            } else {
                const fromIdx = paint.lastIndex >= 0 ? paint.lastIndex : targetIdx;
                const fromVal = paint.lastIndex >= 0 ? paint.lastVal : val;
                const steps = Math.abs(targetIdx - fromIdx);

                if (steps === 0) {
                    const entry = rowEntries[targetIdx];
                    state.weights[entry.block.name] = val;
                    entry.updateVisual(val);
                } else {
                    const dir = targetIdx > fromIdx ? 1 : -1;
                    for (let s = 1; s <= steps; s++) {
                        const idx = fromIdx + dir * s;
                        const entry = rowEntries[idx];
                        if (!entry || (entry.isNonBlock && !paint.onlyNonBlock)) continue;
                        const t = s / steps;
                        const rawInterp = fromVal + (val - fromVal) * t;
                        const v = useSnap ? snapToHalf(rawInterp) : Math.round(rawInterp * 100) / 100;
                        const clamped = Math.max(MIN, Math.min(MAX, v));
                        state.weights[entry.block.name] = clamped;
                        entry.updateVisual(clamped);
                    }
                }
                paint.lastIndex = targetIdx;
                paint.lastVal = val;
            }

            syncToBackingWidget(false);
        }

        function stopAutoScroll() {
            if (paint.scrollRaf !== null) {
                cancelAnimationFrame(paint.scrollRaf);
                paint.scrollRaf = null;
            }
        }

        function tickAutoScroll() {
            paint.scrollRaf = null;
            if (!paint.active || paint.onlyNonBlock) return;

            const rect = listEl.getBoundingClientRect();
            const edge = 26;
            let delta = 0;
            if (paint.lastClientY < rect.top + edge && listEl.scrollTop > 0) {
                delta = -Math.max(2, ((rect.top + edge - paint.lastClientY) / edge) * 9);
            } else if (
                paint.lastClientY > rect.bottom - edge &&
                listEl.scrollTop + listEl.clientHeight < listEl.scrollHeight
            ) {
                delta = Math.max(2, ((paint.lastClientY - (rect.bottom - edge)) / edge) * 9);
            }

            if (delta !== 0) {
                listEl.scrollTop += delta;
                applyPaintPoint(paint.lastClientX, paint.lastClientY, paint.shiftKey, paint.ctrlKey);
                paint.scrollRaf = requestAnimationFrame(tickAutoScroll);
            }
        }

        function ensureAutoScroll() {
            if (paint.scrollRaf === null && paint.active && !paint.onlyNonBlock) {
                const rect = listEl.getBoundingClientRect();
                const edge = 26;
                if (paint.lastClientY < rect.top + edge || paint.lastClientY > rect.bottom - edge) {
                    paint.scrollRaf = requestAnimationFrame(tickAutoScroll);
                }
            }
        }

        function startPaint(e, idx) {
            if (e.button !== 0) return;
            e.stopPropagation();
            hideTooltip();

            const entry = rowEntries[idx];
            if (!entry) return;

            const now = performance.now();
            if (now - lastTapTime < 320 && lastTapIdx === idx) {
                lastTapTime = 0;
                lastTapIdx = -1;
                state.weights[entry.block.name] = 1.0;
                entry.updateVisual(1.0);
                if (presetWidget.value !== "Custom") {
                    presetWidget.value = "Custom";
                }
                syncToBackingWidget(true);
                return;
            }
            lastTapTime = now;
            lastTapIdx = idx;

            const startVal = valueFromClientX(e.clientX, !e.ctrlKey);
            paint.active = true;
            paint.pointerId = e.pointerId;
            paint.onlyNonBlock = entry.isNonBlock;
            paint.startIndex = idx;
            paint.startVal = startVal;
            paint.lastIndex = idx;
            paint.lastVal = startVal;
            paint.lastClientX = e.clientX;
            paint.lastClientY = e.clientY;
            paint.shiftKey = e.shiftKey;
            paint.ctrlKey = e.ctrlKey;
            paint.snapshotWeights = { ...state.weights };

            try {
                listEl.setPointerCapture(e.pointerId);
            } catch (_) {
                // Ignore
            }

            applyPaintPoint(e.clientX, e.clientY, e.shiftKey, e.ctrlKey);
        }

        function finishPaint(e) {
            if (!paint.active) return;
            if (e) e.stopPropagation();
            stopAutoScroll();
            if (paint.pointerId !== null) {
                try {
                    if (listEl.hasPointerCapture(paint.pointerId)) {
                        listEl.releasePointerCapture(paint.pointerId);
                    }
                } catch (_) {
                    // Ignore
                }
            }
            paint.active = false;
            paint.pointerId = null;
            paint.snapshotWeights = null;
            syncToBackingWidget(true);
        }

        listEl.addEventListener("pointermove", (e) => {
            if (!paint.active) return;
            e.stopPropagation();
            paint.lastClientX = e.clientX;
            paint.lastClientY = e.clientY;
            paint.shiftKey = e.shiftKey;
            paint.ctrlKey = e.ctrlKey;
            applyPaintPoint(e.clientX, e.clientY, e.shiftKey, e.ctrlKey);
            ensureAutoScroll();
        });

        listEl.addEventListener("pointerup", finishPaint);
        listEl.addEventListener("pointercancel", finishPaint);

        function render() {
            renderToolbar();
            listEl.innerHTML = "";
            rowEntries = [];

            if (!state.blocks.length) {
                const empty = document.createElement("div");
                Object.assign(empty.style, {
                    padding: "18px 10px",
                    textAlign: "center",
                    color: "#8b949e",
                    lineHeight: "1.5",
                });
                empty.textContent = "Auto mode: run Queue once to detect blocks from LoRA, or select a specific model_type above.";
                listEl.appendChild(empty);
                return;
            }

            state.blocks.forEach((b, idx) => {
                const val = Number(state.weights[b.name] ?? presetDefaultValue(presetWidget.value));
                const tel = state.telemetry[b.name];
                const isEmptyBlock = tel && tel.count === 0;

                const row = document.createElement("div");
                Object.assign(row.style, {
                    display: "flex",
                    alignItems: "center",
                    gap: "6px",
                    height: "19px",
                    padding: "0 2px",
                    borderRadius: "3px",
                    opacity: isEmptyBlock ? "0.52" : "1.0",
                });
                if (b.name === "non_block") {
                    row.style.marginTop = "4px";
                    row.style.paddingTop = "4px";
                    row.style.borderTop = "1px dashed rgba(255,255,255,0.14)";
                }

                const lbl = document.createElement("div");
                lbl.textContent = b.label;
                Object.assign(lbl.style, {
                    width: "64px",
                    flexShrink: "0",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                    color: b.name === "non_block" ? "#d08770" : "#cdd6f4",
                    fontSize: "10.5px",
                });

                const track = document.createElement("div");
                Object.assign(track.style, {
                    position: "relative",
                    flex: "1 1 auto",
                    height: "12px",
                    background: "rgba(255,255,255,0.07)",
                    borderRadius: "3px",
                    cursor: "crosshair",
                    overflow: "hidden",
                });

                const zeroTick = document.createElement("div");
                Object.assign(zeroTick.style, {
                    position: "absolute",
                    left: "50%",
                    top: "0",
                    bottom: "0",
                    width: "1px",
                    background: "rgba(255,255,255,0.28)",
                    pointerEvents: "none",
                });

                const fill = document.createElement("div");
                Object.assign(fill.style, {
                    position: "absolute",
                    top: "1px",
                    bottom: "1px",
                    borderRadius: "2px",
                    pointerEvents: "none",
                });

                const thumb = document.createElement("div");
                Object.assign(thumb.style, {
                    position: "absolute",
                    top: "0",
                    bottom: "0",
                    width: "3px",
                    marginLeft: "-1.5px",
                    background: "#ffffff",
                    borderRadius: "1px",
                    pointerEvents: "none",
                });

                const valEl = document.createElement("div");
                Object.assign(valEl.style, {
                    width: "40px",
                    flexShrink: "0",
                    textAlign: "right",
                    fontSize: "10.5px",
                    cursor: "text",
                });

                function updateVisual(v) {
                    const clamped = Math.max(MIN, Math.min(MAX, Number(v)));
                    const pct = ((clamped - MIN) / RANGE) * 100;
                    const zeroPct = 50;
                    const left = Math.min(zeroPct, pct);
                    const width = Math.abs(pct - zeroPct);
                    fill.style.left = `${left}%`;
                    fill.style.width = `${width}%`;
                    fill.style.background = barColor(clamped);
                    thumb.style.left = `${pct}%`;
                    valEl.textContent = clamped.toFixed(2);
                    valEl.style.color = Math.abs(clamped) < 1e-6
                        ? "#7f849c"
                        : (clamped < 0 ? "#88c0d0" : "#e5e9f0");
                }

                updateVisual(val);

                track.appendChild(fill);
                track.appendChild(zeroTick);
                track.appendChild(thumb);

                track.addEventListener("pointerdown", (e) => startPaint(e, idx));

                valEl.addEventListener("pointerdown", (e) => e.stopPropagation());
                valEl.addEventListener("click", (e) => {
                    e.stopPropagation();
                    hideTooltip();
                    const cur = Number(state.weights[b.name] ?? 1.0);
                    const input = window.prompt(`Weight for ${b.name} [-2.0 .. 2.0]:`, cur.toFixed(2));
                    if (input === null) return;
                    const parsed = parseFloat(input);
                    if (!Number.isNaN(parsed)) {
                        const clamped = Math.max(MIN, Math.min(MAX, Math.round(parsed * 100) / 100));
                        state.weights[b.name] = clamped;
                        updateVisual(clamped);
                        if (presetWidget.value !== "Custom") {
                            presetWidget.value = "Custom";
                        }
                        syncToBackingWidget(true);
                    }
                });

                row.addEventListener("mouseenter", (e) => {
                    if (paint.active) return;
                    row.style.background = "rgba(255,255,255,0.06)";
                    showTooltip(e, buildBlockTooltipHtml(b, Number(state.weights[b.name] ?? 1.0)));
                });
                row.addEventListener("mousemove", (e) => {
                    if (!paint.active && e.buttons === 0) {
                        showTooltip(e, buildBlockTooltipHtml(b, Number(state.weights[b.name] ?? 1.0)));
                    }
                });
                row.addEventListener("mouseleave", () => {
                    row.style.background = "transparent";
                    if (!paint.active) hideTooltip();
                });

                row.appendChild(lbl);
                row.appendChild(track);
                row.appendChild(valEl);
                listEl.appendChild(row);

                rowEntries.push({
                    index: idx,
                    block: b,
                    isNonBlock: b.name === "non_block",
                    row,
                    track,
                    updateVisual,
                });
            });
        }

        function loadFromModelType(modelTypeName) {
            const spec = ARCH_PRESET_BLOCKS[modelTypeName];
            if (!spec) {
                if (!state.blocks.length) {
                    state.arch_id = "auto";
                    state.display_name = "Auto";
                }
                render();
                return;
            }
            const nextBlocks = spec.blocks();
            const defVal = presetDefaultValue(presetWidget.value);
            const nextWeights = {};
            nextBlocks.forEach(b => {
                if (presetWidget.value === "Custom" && Object.prototype.hasOwnProperty.call(state.weights, b.name)) {
                    nextWeights[b.name] = state.weights[b.name];
                } else {
                    nextWeights[b.name] = defVal;
                }
            });
            state.arch_id = spec.arch_id;
            state.display_name = modelTypeName;
            state.confidence = 1.0;
            state.reason = `Manual selection: ${modelTypeName}`;
            state.blocks = nextBlocks;
            state.weights = nextWeights;
            state.telemetry = {};
            syncToBackingWidget(true);
            render();
        }

        function restoreFromBackingWidget() {
            const raw = weightsWidget.value;
            if (raw && typeof raw === "string" && raw.trim() !== "" && raw.trim() !== "{}") {
                try {
                    const parsed = JSON.parse(raw);
                    if (parsed && Array.isArray(parsed.blocks) && parsed.blocks.length > 0) {
                        state.arch_id = parsed.arch_id || "auto";
                        state.display_name = parsed.display_name || modelTypeWidget.value || "Auto";
                        state.blocks = parsed.blocks;
                        state.weights = parsed.weights || {};
                        render();
                        return;
                    }
                } catch (_) {
                    // Fallback to model_type
                }
            }
            loadFromModelType(modelTypeWidget.value);
        }

        const origPresetCb = presetWidget.callback;
        presetWidget.callback = function (value) {
            if (origPresetCb) origPresetCb.apply(this, arguments);
            if (value !== "Custom") {
                applyPresetValues(value);
                syncToBackingWidget(true);
                render();
            }
        };

        const origModelTypeCb = modelTypeWidget.callback;
        modelTypeWidget.callback = function (value) {
            if (origModelTypeCb) origModelTypeCb.apply(this, arguments);
            if (value === "Auto") {
                state.display_name = state.blocks.length ? state.display_name : "Auto";
                render();
            } else {
                loadFromModelType(value);
            }
        };

        const origOnExecuted = node.onExecuted;
        node.onExecuted = function (message) {
            if (origOnExecuted) origOnExecuted.apply(this, arguments);
            const meta = message?.meta?.[0];
            if (!meta || !Array.isArray(meta.blocks)) return;

            state.arch_id = meta.arch_id || "unknown";
            state.display_name = meta.display_name || "Unknown";
            state.confidence = Number(meta.confidence ?? 0);
            state.reason = meta.reason || "";
            state.blocks = meta.blocks.map(b => ({
                name: b.name,
                label: b.label,
                group: b.group,
                desc: b.desc,
            }));
            state.telemetry = {};
            meta.blocks.forEach(b => {
                state.telemetry[b.name] = {
                    count: b.count ?? 0,
                    total_targets: b.total_targets ?? 0,
                    targets: b.targets || [],
                };
            });
            state.weights = meta.weights || {};
            syncToBackingWidget(true);
            render();
        };

        const origOnConfigure = node.onConfigure;
        node.onConfigure = function () {
            if (origOnConfigure) origOnConfigure.apply(this, arguments);
            setTimeout(() => restoreFromBackingWidget(), 0);
        };

        const origOnRemoved = node.onRemoved;
        node.onRemoved = function () {
            stopAutoScroll();
            hideTooltip();
            if (origOnRemoved) origOnRemoved.apply(this, arguments);
        };

        if (!node.size || node.size[1] < 420) {
            node.setSize([Math.max(node.size?.[0] || 310, 310), 460]);
        }
        restoreFromBackingWidget();
    },
});