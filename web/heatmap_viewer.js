import { app } from "../../scripts/app.js";

// ---------------------------------------------------------------------------
// Color & Normalization Helpers (Matches Python Scanner Palette)
// ---------------------------------------------------------------------------

function lerp(a, b, t) {
    return a + (b - a) * t;
}

function valueToCssRgb(norm, status) {
    if (status !== "active") {
        return "#ffffff";
    }
    const t = Math.max(0, Math.min(1, Number(norm) || 0));
    const cGreen = [34, 197, 94];
    const cYellow = [250, 204, 21];
    const cRed = [239, 68, 68];

    let r, g, b;
    if (t <= 0.5) {
        const u = t * 2.0;
        r = Math.round(lerp(cGreen[0], cYellow[0], u));
        g = Math.round(lerp(cGreen[1], cYellow[1], u));
        b = Math.round(lerp(cGreen[2], cYellow[2], u));
    } else {
        const u = (t - 0.5) * 2.0;
        r = Math.round(lerp(cYellow[0], cRed[0], u));
        g = Math.round(lerp(cYellow[1], cRed[1], u));
        b = Math.round(lerp(cYellow[2], cRed[2], u));
    }
    return `rgb(${r}, ${g}, ${b})`;
}

function percentileSorted(sortedArr, p) {
    if (!sortedArr.length) return 0;
    if (sortedArr.length === 1) return sortedArr[0];
    const idx = (p / 100) * (sortedArr.length - 1);
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    if (lo === hi) return sortedArr[lo];
    return lerp(sortedArr[lo], sortedArr[hi], idx - lo);
}

function normalizeActiveValues(values, scaleMode) {
    if (!values.length) {
        return { norms: [], low: 0, high: 0 };
    }

    let vMin = Infinity;
    let vMax = -Infinity;
    for (const v of values) {
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
    }

    if (scaleMode === "Linear") {
        if (vMax <= vMin + 1e-18) {
            return { norms: values.map(() => 1.0), low: vMin, high: vMax };
        }
        const span = vMax - vMin;
        return {
            norms: values.map(v => Math.max(0, Math.min(1, (v - vMin) / span))),
            low: vMin,
            high: vMax,
        };
    }

    if (scaleMode === "Percentile (98%)") {
        const sorted = [...values].sort((a, b) => a - b);
        let pLow = percentileSorted(sorted, 2);
        let pHigh = percentileSorted(sorted, 98);
        if (pHigh <= pLow + 1e-18) {
            pLow = vMin;
            pHigh = vMax;
        }
        if (pHigh <= pLow + 1e-18) {
            return { norms: values.map(() => 1.0), low: pLow, high: pHigh };
        }
        const span = pHigh - pLow;
        return {
            norms: values.map(v => Math.max(0, Math.min(1, (v - pLow) / span))),
            low: pLow,
            high: pHigh,
        };
    }

    // Default fallback: Logarithmic
    const eps = 1e-12;
    const logs = values.map(v => Math.log10(Math.max(v, eps)));
    let lMin = Infinity;
    let lMax = -Infinity;
    for (const lv of logs) {
        if (lv < lMin) lMin = lv;
        if (lv > lMax) lMax = lv;
    }
    if (lMax <= lMin + 1e-18) {
        return { norms: values.map(() => 1.0), low: vMin, high: vMax };
    }
    const span = lMax - lMin;
    return {
        norms: logs.map(lv => Math.max(0, Math.min(1, (lv - lMin) / span))),
        low: vMin,
        high: vMax,
    };
}

function fmtNum(val, digits = 5) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
    const n = Number(val);
    if (n === 0) return "0";
    if (Math.abs(n) < 1e-4 || Math.abs(n) >= 1e5) return n.toExponential(3);
    return Number(n.toPrecision(digits)).toString();
}

// ---------------------------------------------------------------------------
// Interactive Heatmap Widget Controller
// ---------------------------------------------------------------------------

const METRIC_LABELS = {
    value: "Default",
    rms: "RMS",
    frobenius: "Frobenius",
    spectral: "Spectral",
    rel_mean: "Rel Mean (%)",
    rel_max: "Rel Peak (%)",
    early_rel: "Early Rel (%)",
    mid_rel: "Mid Rel (%)",
    late_rel: "Late Rel (%)",
    delta_rms: "Delta RMS",
    abs_norm: "Delta L2",
};

const PERCENT_METRICS = new Set([
    "rel_mean",
    "rel_max",
    "early_rel",
    "mid_rel",
    "late_rel",
]);

function createHeatmapWidget(node) {
    const root = document.createElement("div");
    root.style.cssText = [
        "display: flex",
        "flex-direction: column",
        "width: 100%",
        "height: 100%",
        "min-height: 0",
        "box-sizing: border-box",
        "background: #181a20",
        "color: #e2e8f0",
        "font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
        "font-size: 11px",
        "border: 1px solid #2d3341",
        "border-radius: 6px",
        "overflow: hidden",
        "user-select: none",
        "position: relative",
    ].join(";");

    // Prevent LiteGraph from hijacking mouse clicks inside toolbar/controls
    const stopEvent = (e) => e.stopPropagation();

    // --- Header & Toolbar ---
    const header = document.createElement("div");
    header.style.cssText = [
        "padding: 6px 8px",
        "background: #20232c",
        "border-bottom: 1px solid #2d3341",
        "display: flex",
        "flex-direction: column",
        "gap: 5px",
        "flex-shrink: 0",
    ].join(";");

    const titleEl = document.createElement("div");
    titleEl.style.cssText =
        "font-weight: 600; font-size: 12px; color: #f8fafc; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;";
    titleEl.textContent = "Trolljump Heatmap Viewer";

    const subtitleEl = document.createElement("div");
    subtitleEl.style.cssText =
        "font-size: 10px; color: #94a3b8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;";
    subtitleEl.textContent = "Run a scanner node connected to the heatmap input.";

    const toolbar = document.createElement("div");
    toolbar.style.cssText = "display: flex; flex-wrap: wrap; align-items: center; gap: 6px;";
    toolbar.addEventListener("pointerdown", stopEvent);
    toolbar.addEventListener("mousedown", stopEvent);

    const ctrlStyle = [
        "background: #12141a",
        "color: #e2e8f0",
        "border: 1px solid #334155",
        "border-radius: 4px",
        "padding: 2px 5px",
        "font-size: 11px",
        "font-family: inherit",
        "outline: none",
    ].join(";");

    const metricSelect = document.createElement("select");
    metricSelect.title = "Metric";
    metricSelect.style.cssText = ctrlStyle;

    const scaleSelect = document.createElement("select");
    scaleSelect.title = "Normalization Scale";
    scaleSelect.style.cssText = ctrlStyle;
    for (const mode of ["Percentile (98%)", "Logarithmic", "Linear"]) {
        const opt = document.createElement("option");
        opt.value = mode;
        opt.textContent = mode;
        scaleSelect.appendChild(opt);
    }
    scaleSelect.value = "Percentile (98%)";

    const searchInput = document.createElement("input");
    searchInput.type = "text";
    searchInput.placeholder = "Filter key...";
    searchInput.style.cssText = `${ctrlStyle}; width: 105px;`;

    const hideEmptyLabel = document.createElement("label");
    hideEmptyLabel.style.cssText =
        "display: inline-flex; align-items: center; gap: 4px; cursor: pointer; color: #cbd5e1; font-size: 10px;";
    const hideEmptyCheck = document.createElement("input");
    hideEmptyCheck.type = "checkbox";
    hideEmptyCheck.style.margin = "0";
    hideEmptyLabel.append(hideEmptyCheck, document.createTextNode("Hide Empty"));

    const sizeWrap = document.createElement("div");
    sizeWrap.style.cssText = "display: inline-flex; align-items: center; gap: 3px; color: #94a3b8; font-size: 10px;";
    const sizeLabel = document.createElement("span");
    sizeLabel.textContent = "Cell:";
    const sizeRange = document.createElement("input");
    sizeRange.type = "range";
    sizeRange.min = "12";
    sizeRange.max = "44";
    sizeRange.step = "2";
    sizeRange.value = "22";
    sizeRange.style.cssText = "width: 60px; accent-color: #22c55e;";
    sizeWrap.append(sizeLabel, sizeRange);

    const saveBtn = document.createElement("button");
    saveBtn.type = "button";
    saveBtn.textContent = "PNG";
    saveBtn.title = "Export heatmap canvas as PNG";
    saveBtn.style.cssText = `${ctrlStyle}; cursor: pointer; margin-left: auto; padding: 2px 7px;`;

    toolbar.append(metricSelect, scaleSelect, searchInput, hideEmptyLabel, sizeWrap, saveBtn);
    header.append(titleEl, subtitleEl, toolbar);

    // --- Scrollable Canvas Viewport ---
    const viewport = document.createElement("div");
    viewport.style.cssText = [
        "flex: 1 1 auto",
        "overflow: auto",
        "position: relative",
        "background: #181a20",
        "min-height: 80px",
    ].join(";");

    // Allow scrolling inside large heatmaps without zooming ComfyUI canvas
    viewport.addEventListener(
        "wheel",
        (e) => {
            const canScrollY = viewport.scrollHeight > viewport.clientHeight;
            const canScrollX = viewport.scrollWidth > viewport.clientWidth;
            if (canScrollY || canScrollX) {
                e.stopPropagation();
            }
        },
        { passive: true }
    );

    const canvas = document.createElement("canvas");
    canvas.style.cssText = "display: block; cursor: crosshair;";
    viewport.appendChild(canvas);

    // --- Floating Hover Tooltip ---
    const tooltip = document.createElement("div");
    tooltip.style.cssText = [
        "position: absolute",
        "pointer-events: none",
        "display: none",
        "z-index: 20",
        "background: rgba(15, 23, 42, 0.96)",
        "border: 1px solid #475569",
        "border-radius: 5px",
        "padding: 6px 8px",
        "color: #f1f5f9",
        "font-size: 11px",
        "line-height: 1.45",
        "box-shadow: 0 6px 18px rgba(0, 0, 0, 0.55)",
        "max-width: 320px",
        "white-space: pre-wrap",
        "word-break: break-all",
    ].join(";");
    root.appendChild(tooltip);

    // --- Footer Legend & Status Bar ---
    const footer = document.createElement("div");
    footer.style.cssText = [
        "padding: 5px 8px",
        "background: #20232c",
        "border-top: 1px solid #2d3341",
        "display: flex",
        "flex-wrap: wrap",
        "align-items: center",
        "justify-content: space-between",
        "gap: 8px",
        "font-size: 10px",
        "color: #94a3b8",
        "flex-shrink: 0",
    ].join(";");

    const legendLeft = document.createElement("div");
    legendLeft.style.cssText = "display: flex; align-items: center; gap: 8px;";
    legendLeft.innerHTML = [
        `<span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;background:#fff;border:1px solid #cbd5e1;display:inline-block;"></span>Unused</span>`,
        `<span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;background:#fff;border:1px solid #cbd5e1;display:inline-block;position:relative;"><svg width="10" height="10" style="display:block;"><line x1="2" y1="2" x2="8" y2="8" stroke="#94a3b8" stroke-width="1"/><line x1="8" y1="2" x2="2" y2="8" stroke="#94a3b8" stroke-width="1"/></svg></span>Zeroed</span>`,
        `<span style="display:inline-flex;align-items:center;gap:4px;"><span id="tj-low">0</span><span style="width:84px;height:10px;border:1px solid #334155;background:linear-gradient(to right,#22c55e,#facc15,#ef4444);display:inline-block;"></span><span id="tj-high">1</span></span>`,
    ].join("");

    const statusRight = document.createElement("div");
    statusRight.style.cssText =
        "color: #cbd5e1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;";
    statusRight.textContent = "Hover a cell for details | Click to copy key";

    footer.append(legendLeft, statusRight);
    root.append(header, viewport, footer);

    // -----------------------------------------------------------------------
    // Internal State & Derived View Model
    // -----------------------------------------------------------------------

    const state = {
        rawData: null,
        metricKey: "spectral",
        metricLabels: {},
        metricUnits: {},
        scaleMode: "Percentile (98%)",
        userChangedMetric: false,
        userChangedScale: false,
        hideEmpty: false,
        filterText: "",
        cellSize: 22,
        hovered: null, // { vrIdx, cIdx }
        layout: null,  // geometry for hit-testing
        view: null,    // normalized visible rows/cells
        copyTimer: null,
        lastViewportW: 0,
        lastViewportH: 0,
        rafResize: null,
    };

    function getMetricUnit(key) {
        if (state.metricUnits[key] !== undefined) {
            return state.metricUnits[key];
        }
        return PERCENT_METRICS.has(key) ? "%" : "";
    }

    function getMetricLabel(key) {
        return state.metricLabels[key] || METRIC_LABELS[key] || key.toUpperCase();
    }

    function detectMetricOptions(data) {
        const available = [];
        const labelOverride = {};
        const unitOverride = {};
        const seen = new Set();

        const addOpt = (key, label, unit) => {
            if (!key || seen.has(key)) return;
            seen.add(key);
            available.push(key);
            if (label) labelOverride[key] = label;
            if (unit !== undefined) unitOverride[key] = unit;
        };

        // Prefer explicit metric_options list when provided by the scanner
        if (Array.isArray(data?.metric_options) && data.metric_options.length) {
            for (const opt of data.metric_options) {
                if (opt && opt.key) {
                    addOpt(opt.key, opt.label, opt.unit);
                }
            }
        } else {
            const cells = data?.cells || [];
            let sample = null;
            for (const row of cells) {
                for (const c of row) {
                    if (c && c.status === "active") {
                        sample = c;
                        break;
                    }
                }
                if (sample) break;
            }
            if (sample) {
                for (const k of [
                    "spectral",
                    "rms",
                    "frobenius",
                    "rel_mean",
                    "rel_max",
                    "early_rel",
                    "mid_rel",
                    "late_rel",
                    "delta_rms",
                    "abs_norm",
                ]) {
                    if (typeof sample[k] === "number") addOpt(k);
                }
            }
            if (data?.metric_key && sample && typeof sample[data.metric_key] === "number") {
                addOpt(data.metric_key);
            }
        }

        if (!available.length) {
            addOpt("value", "Default", "");
        }

        state.metricLabels = labelOverride;
        state.metricUnits = unitOverride;

        metricSelect.innerHTML = "";
        for (const key of available) {
            const opt = document.createElement("option");
            opt.value = key;
            opt.textContent = getMetricLabel(key);
            metricSelect.appendChild(opt);
        }

        // Preserve user's explicit selection if still available; otherwise default to spectral
        if (state.userChangedMetric && seen.has(state.metricKey)) {
            metricSelect.value = state.metricKey;
        } else if (seen.has("spectral")) {
            state.metricKey = "spectral";
            metricSelect.value = "spectral";
        } else if (data?.metric_key && seen.has(data.metric_key)) {
            state.metricKey = data.metric_key;
            metricSelect.value = data.metric_key;
        } else {
            state.metricKey = available[0];
            metricSelect.value = state.metricKey;
        }
    }

    function rebuildViewModel() {
        const data = state.rawData;
        if (!data || !Array.isArray(data.rows) || !Array.isArray(data.cols)) {
            state.view = null;
            return;
        }

        const mKey = state.metricKey;
        const unit = getMetricUnit(mKey);
        const filterQ = state.filterText.trim().toLowerCase();

        // Collect visible rows
        const visRows = [];
        for (let rIdx = 0; rIdx < data.rows.length; rIdx++) {
            const row = data.rows[rIdx];
            if (state.hideEmpty && (row.active_count || 0) === 0) {
                continue;
            }
            visRows.push({ origIdx: rIdx, row });
        }

        // Gather active metric values across visible cells for normalization
        const activeCoords = [];
        const activeVals = [];
        for (let vr = 0; vr < visRows.length; vr++) {
            const origRow = data.cells[visRows[vr].origIdx] || [];
            for (let c = 0; c < data.cols.length; c++) {
                const cell = origRow[c];
                if (cell && cell.status === "active") {
                    const val = typeof cell[mKey] === "number" ? cell[mKey] : (Number(cell.value) || 0);
                    if (val > 0) {
                        activeCoords.push([vr, c]);
                        activeVals.push(val);
                    }
                }
            }
        }

        const { norms, low, high } = normalizeActiveValues(activeVals, state.scaleMode);
        const normMap = new Map();
        for (let i = 0; i < activeCoords.length; i++) {
            normMap.set(`${activeCoords[i][0]}:${activeCoords[i][1]}`, norms[i]);
        }

        // Build row means & cell matrix
        let maxRowMean = 0;
        const rowsOut = [];
        const cellsOut = [];

        for (let vr = 0; vr < visRows.length; vr++) {
            const { origIdx, row } = visRows[vr];
            const origRow = data.cells[origIdx] || [];
            const rowCells = [];
            let sumVal = 0;
            let cntVal = 0;

            for (let c = 0; c < data.cols.length; c++) {
                const cell =
                    origRow[c] || {
                        status: "missing",
                        value: 0,
                        norm: 0,
                        key: `${row.label}.${data.cols[c].label}`,
                    };
                const val = typeof cell[mKey] === "number" ? cell[mKey] : (Number(cell.value) || 0);
                let status = cell.status || "missing";
                if (status === "active" && val <= 0) {
                    status = "zero";
                }
                const norm = status === "active" ? (normMap.get(`${vr}:${c}`) ?? 0) : 0;

                if (status === "active") {
                    sumVal += val;
                    cntVal += 1;
                }

                const haystack = `${cell.key || ""} ${row.label} ${data.cols[c].label}`.toLowerCase();
                const matched = !filterQ || haystack.includes(filterQ);

                rowCells.push({
                    raw: cell,
                    status,
                    val,
                    norm,
                    matched,
                });
            }

            const mean = cntVal > 0 ? sumVal / cntVal : 0;
            if (mean > maxRowMean) maxRowMean = mean;

            rowsOut.push({
                ...row,
                displayMean: mean,
            });
            cellsOut.push(rowCells);
        }

        state.view = {
            rows: rowsOut,
            cols: data.cols,
            cells: cellsOut,
            low,
            high,
            maxRowMean,
            hasFilter: Boolean(filterQ),
        };

        const lowSpan = legendLeft.querySelector("#tj-low");
        const highSpan = legendLeft.querySelector("#tj-high");
        if (lowSpan) lowSpan.textContent = `${fmtNum(low, 4)}${unit}`;
        if (highSpan) highSpan.textContent = `${fmtNum(high, 4)}${unit}`;
    }

    function drawHeatmap() {
        const ctx = canvas.getContext("2d");
        const dpr = window.devicePixelRatio || 1;
        const view = state.view;

        if (!view || !view.rows.length || !view.cols.length) {
            const w = Math.max(360, viewport.clientWidth || 420);
            const h = Math.max(120, viewport.clientHeight || 160);
            canvas.width = Math.round(w * dpr);
            canvas.height = Math.round(h * dpr);
            canvas.style.width = `${w}px`;
            canvas.style.height = `${h}px`;
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            ctx.fillStyle = "#181a20";
            ctx.fillRect(0, 0, w, h);
            ctx.fillStyle = "#94a3b8";
            ctx.font = "12px ui-monospace, Consolas, monospace";
            ctx.fillText(
                state.rawData
                    ? "No rows to display (try unchecking Hide Empty)."
                    : "Waiting for HEATMAP_DATA...",
                18,
                40
            );
            state.layout = null;
            return;
        }

        const cell = state.cellSize;
        const gap = cell >= 18 ? 2 : 1;
        const step = cell + gap;
        const fontPx = Math.max(9, Math.min(12, Math.floor(cell * 0.48)));
        const fontSpec = `${fontPx}px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`;

        ctx.font = fontSpec;
        let maxRowW = 40;
        for (const r of view.rows) {
            const w = ctx.measureText(r.label).width;
            if (w > maxRowW) maxRowW = w;
        }
        let maxColW = 30;
        for (const c of view.cols) {
            const w = ctx.measureText(c.label).width;
            if (w > maxColW) maxColW = w;
        }

        const padX = 14;
        const padTop = 10;
        const padBottom = 14;
        const rotHeaderH = Math.ceil((maxColW + fontPx) * 0.72) + 12;
        const rotRightPad = Math.ceil(maxColW * 0.72) + 18;

        const groupBreaks = new Set();
        for (let r = 1; r < view.rows.length; r++) {
            if (view.rows[r].group !== view.rows[r - 1].group) {
                groupBreaks.add(r);
            }
        }
        const groupGap = Math.max(6, Math.floor(cell / 3));

        const leftMargin = Math.ceil(padX + maxRowW + 12);
        const gridTop = padTop + rotHeaderH;
        const gridW = view.cols.length * step - gap;

        // Precompute exact Y coordinate of every row for fast rendering and hit-testing
        const rowYs = [];
        let yCursor = gridTop;
        for (let r = 0; r < view.rows.length; r++) {
            if (groupBreaks.has(r)) {
                yCursor += groupGap;
            }
            rowYs.push(yCursor);
            yCursor += step;
        }
        const gridH = yCursor - gap - gridTop;

        const meanColGap = 14;
        const meanBarW = Math.max(46, Math.min(80, cell * 3));
        const meanX0 = leftMargin + gridW + meanColGap;

        const totalW = Math.max(
            leftMargin + gridW + meanColGap + meanBarW + 18,
            leftMargin + gridW + rotRightPad,
            viewport.clientWidth || 300
        );
        const totalH = gridTop + gridH + padBottom;

        canvas.width = Math.round(totalW * dpr);
        canvas.height = Math.round(totalH * dpr);
        canvas.style.width = `${totalW}px`;
        canvas.style.height = `${totalH}px`;

        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = "#181a20";
        ctx.fillRect(0, 0, totalW, totalH);

        // Column headers rotated -45 deg
        ctx.font = fontSpec;
        ctx.textBaseline = "middle";
        for (let c = 0; c < view.cols.length; c++) {
            const cx = leftMargin + c * step + cell / 2;
            const cy = gridTop - 6;
            const isHoveredCol = state.hovered && state.hovered.cIdx === c;
            ctx.save();
            ctx.translate(cx, cy);
            ctx.rotate(-Math.PI / 4);
            ctx.fillStyle = isHoveredCol ? "#facc15" : "#cbd5e1";
            ctx.textAlign = "left";
            ctx.fillText(view.cols[c].label, 0, 0);
            ctx.restore();
        }

        // Mean bar header
        ctx.fillStyle = "#94a3b8";
        ctx.textAlign = "left";
        ctx.fillText("Mean", meanX0, gridTop - 8);

        // Draw rows & cells
        for (let r = 0; r < view.rows.length; r++) {
            const y0 = rowYs[r];

            if (groupBreaks.has(r)) {
                const divY = y0 - Math.floor(groupGap / 2);
                ctx.strokeStyle = "#475569";
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(padX, divY + 0.5);
                ctx.lineTo(meanX0 + meanBarW, divY + 0.5);
                ctx.stroke();
            }

            const isHoveredRow = state.hovered && state.hovered.vrIdx === r;

            // Row label
            ctx.fillStyle = isHoveredRow ? "#facc15" : "#cbd5e1";
            ctx.textAlign = "right";
            ctx.textBaseline = "middle";
            ctx.fillText(view.rows[r].label, leftMargin - 8, y0 + cell / 2);

            // Grid cells
            for (let c = 0; c < view.cols.length; c++) {
                const x0 = leftMargin + c * step;
                const cellObj = view.cells[r][c];
                const dimmed = view.hasFilter && !cellObj.matched;

                ctx.save();
                if (dimmed) ctx.globalAlpha = 0.2;

                ctx.fillStyle = valueToCssRgb(cellObj.norm, cellObj.status);
                ctx.fillRect(x0, y0, cell, cell);

                ctx.strokeStyle = cellObj.status !== "active" ? "#cbd5e1" : "#2d3341";
                ctx.lineWidth = 1;
                ctx.strokeRect(x0 + 0.5, y0 + 0.5, cell - 1, cell - 1);

                // Subtle gray cross inside explicitly zeroed/pruned cells
                if (cellObj.status === "zero" && cell >= 14) {
                    const m = Math.max(3, Math.floor(cell / 4));
                    ctx.strokeStyle = "#94a3b8";
                    ctx.beginPath();
                    ctx.moveTo(x0 + m, y0 + m);
                    ctx.lineTo(x0 + cell - m, y0 + cell - m);
                    ctx.moveTo(x0 + cell - m, y0 + m);
                    ctx.lineTo(x0 + m, y0 + cell - m);
                    ctx.stroke();
                }

                // Highlight filter matches subtly
                if (view.hasFilter && cellObj.matched) {
                    ctx.strokeStyle = "#38bdf8";
                    ctx.lineWidth = 1.5;
                    ctx.strokeRect(x0 + 1, y0 + 1, cell - 2, cell - 2);
                }

                ctx.restore();
            }

            // Row mean mini bar
            const barH = Math.max(6, cell - 6);
            const barY = y0 + Math.floor((cell - barH) / 2);
            ctx.fillStyle = "#282c38";
            ctx.fillRect(meanX0, barY, meanBarW, barH);

            if (view.maxRowMean > 0 && view.rows[r].displayMean > 0) {
                const frac = Math.min(1, view.rows[r].displayMean / view.maxRowMean);
                const fillW = Math.max(2, Math.round(meanBarW * frac));
                ctx.fillStyle = valueToCssRgb(frac, "active");
                ctx.fillRect(meanX0, barY, fillW, barH);
            }
        }

        // Hovered cell crisp outline
        if (state.hovered) {
            const { vrIdx, cIdx } = state.hovered;
            if (vrIdx >= 0 && vrIdx < view.rows.length && cIdx >= 0 && cIdx < view.cols.length) {
                const hx = leftMargin + cIdx * step;
                const hy = rowYs[vrIdx];
                ctx.strokeStyle = "#ffffff";
                ctx.lineWidth = 2;
                ctx.strokeRect(hx + 1, hy + 1, cell - 2, cell - 2);
            }
        }

        state.layout = {
            leftMargin,
            step,
            cell,
            rowYs,
            numRows: view.rows.length,
            numCols: view.cols.length,
            totalW,
            totalH,
        };
    }

    // Converts screen pointer coordinates into unscaled canvas CSS coordinates
    // so hit-testing stays exact at any ComfyUI LiteGraph canvas zoom level.
    function getCanvasCoords(e) {
        const rect = canvas.getBoundingClientRect();
        const logicalW = canvas.offsetWidth || state.layout?.totalW || rect.width || 1;
        const logicalH = canvas.offsetHeight || state.layout?.totalH || rect.height || 1;
        const scaleX = rect.width > 0 ? logicalW / rect.width : 1;
        const scaleY = rect.height > 0 ? logicalH / rect.height : 1;
        return {
            x: (e.clientX - rect.left) * scaleX,
            y: (e.clientY - rect.top) * scaleY,
        };
    }

    function hitTest(canvasX, canvasY) {
        const L = state.layout;
        if (!L) return null;

        const relX = canvasX - L.leftMargin;
        if (relX < 0) return null;
        const cIdx = Math.floor(relX / L.step);
        if (cIdx < 0 || cIdx >= L.numCols) return null;
        if (relX - cIdx * L.step > L.cell) return null;

        for (let r = 0; r < L.numRows; r++) {
            const y0 = L.rowYs[r];
            if (canvasY >= y0 && canvasY <= y0 + L.cell) {
                return { vrIdx: r, cIdx };
            }
        }
        return null;
    }

    function updateTooltip(hit, clientX, clientY) {
        if (!hit || !state.view) {
            tooltip.style.display = "none";
            return;
        }

        const row = state.view.rows[hit.vrIdx];
        const col = state.view.cols[hit.cIdx];
        const cellObj = state.view.cells[hit.vrIdx][hit.cIdx];
        const raw = cellObj.raw;

        const statusBadge =
            cellObj.status === "active"
                ? `<span style="color:#4ade80;font-weight:700;">ACTIVE</span>`
                : cellObj.status === "zero"
                    ? `<span style="color:#facc15;font-weight:700;">ZEROED</span>`
                    : `<span style="color:#94a3b8;font-weight:700;">MISSING</span>`;

        const lines = [
            `<div style="font-weight:700;color:#f8fafc;margin-bottom:2px;">${raw.key || `${row.label}.${col.label}`}</div>`,
            `<div>Status: ${statusBadge} | Cell: ${row.label} &times; ${col.label}</div>`,
        ];

        if (cellObj.status !== "missing") {
            const metricTitle = getMetricLabel(state.metricKey);
            const unit = getMetricUnit(state.metricKey);
            lines.push(
                `<div>${metricTitle}: <b style="color:#fde047;">${fmtNum(cellObj.val, 6)}${unit}</b> (norm ${(cellObj.norm * 100).toFixed(1)}%)</div>`
            );

            // Static scanner metrics
            const staticMetrics = [];
            if (typeof raw.rms === "number") staticMetrics.push(`RMS=${fmtNum(raw.rms, 5)}`);
            if (typeof raw.frobenius === "number") staticMetrics.push(`Frob=${fmtNum(raw.frobenius, 5)}`);
            if (typeof raw.spectral === "number") staticMetrics.push(`Spec=${fmtNum(raw.spectral, 5)}`);
            if (staticMetrics.length) {
                lines.push(`<div style="color:#cbd5e1;">${staticMetrics.join(" | ")}</div>`);
            }

            // Dynamic profiler metrics & Early/Mid/Late phase breakdown
            if (typeof raw.rel_mean === "number") {
                lines.push(
                    `<div style="color:#cbd5e1;">Rel=${fmtNum(raw.rel_mean, 4)}% (peak ${fmtNum(raw.rel_max, 4)}%) | dRMS=${fmtNum(raw.delta_rms, 4)}</div>`
                );
                lines.push(
                    `<div style="color:#93c5fd;">Phases E/M/L: ${fmtNum(raw.early_rel, 3)}% &rarr; ${fmtNum(raw.mid_rel, 3)}% &rarr; ${fmtNum(raw.late_rel, 3)}%</div>`
                );
            }

            // Stack analyzer extra details
            if (Array.isArray(raw.loras) && raw.loras.length) {
                if (raw.top_pair) {
                    lines.push(`<div style="color:#fda4af;">Top pair: ${raw.top_pair}</div>`);
                }
                if (typeof raw.cancellation_pct === "number" && raw.overlap_count >= 2) {
                    lines.push(
                        `<div style="color:#cbd5e1;">SumRMS=${fmtNum(raw.sum_rms, 4)} | NetRMS=${fmtNum(raw.net_rms, 4)} | Cancel=${fmtNum(raw.cancellation_pct, 3)}%</div>`
                    );
                }
                lines.push(`<div style="color:#a7f3d0;">LoRAs (${raw.loras.length}): ${raw.loras.join(", ")}</div>`);
            }

            const metaParts = [];
            if (raw.rank !== null && raw.rank !== undefined) metaParts.push(`r=${raw.rank}`);
            if (raw.alpha !== null && raw.alpha !== undefined) metaParts.push(`alpha=${fmtNum(raw.alpha, 4)}`);
            if (raw.scale !== null && raw.scale !== undefined) metaParts.push(`scale=${fmtNum(raw.scale, 4)}`);
            if (Array.isArray(raw.shape) && raw.shape.length) metaParts.push(`shape=${raw.shape.join("x")}`);
            if (typeof raw.steps_fired === "number" && raw.steps_fired > 0) metaParts.push(`calls=${raw.steps_fired}`);
            if (raw.patch_type && raw.patch_type !== "none") {
                const cnt = raw.patch_count > 1 ? ` x${raw.patch_count}` : "";
                metaParts.push(`${raw.patch_type}${cnt}`);
            }
            if (metaParts.length) {
                lines.push(`<div style="color:#94a3b8;">${metaParts.join(" | ")}</div>`);
            }
        }

        lines.push(`<div style="color:#64748b;margin-top:2px;font-size:10px;">Click cell to copy tensor key</div>`);
        tooltip.innerHTML = lines.join("");
        tooltip.style.display = "block";

        // Position tooltip in unscaled root coordinates (zoom-safe)
        const rootRect = root.getBoundingClientRect();
        const rootW = root.offsetWidth || rootRect.width || 1;
        const rootH = root.offsetHeight || rootRect.height || 1;
        const scaleX = rootRect.width > 0 ? rootW / rootRect.width : 1;
        const scaleY = rootRect.height > 0 ? rootH / rootRect.height : 1;

        const localX = (clientX - rootRect.left) * scaleX;
        const localY = (clientY - rootRect.top) * scaleY;

        const tipW = tooltip.offsetWidth || 220;
        const tipH = tooltip.offsetHeight || 90;
        let x = localX + 14;
        let y = localY + 14;
        if (x + tipW > rootW - 6) x = Math.max(6, localX - tipW - 14);
        if (y + tipH > rootH - 6) y = Math.max(6, localY - tipH - 14);

        tooltip.style.left = `${x}px`;
        tooltip.style.top = `${y}px`;
    }

    function refreshAll() {
        rebuildViewModel();
        drawHeatmap();
    }

    function loadHeatmapData(data) {
        state.rawData = data;
        state.hovered = null;
        tooltip.style.display = "none";

        titleEl.textContent = data?.title || "Trolljump Heatmap Viewer";
        subtitleEl.textContent = data?.subtitle || "";

        detectMetricOptions(data);

        // Keep Percentile (98%) as default scale unless the user explicitly changed it
        scaleSelect.value = state.scaleMode;

        const st = data?.stats || {};
        if (typeof st.active_cells === "number") {
            const callsPart = typeof st.captured_calls === "number" ? ` | Calls: ${st.captured_calls}` : "";
            statusRight.textContent = `Active: ${st.active_cells}/${st.total_cells} | Zeroed: ${st.zero_cells || 0}${callsPart} | Click cell to copy key`;
        }

        refreshAll();
    }

    // --- Event Listeners ---
    metricSelect.addEventListener("change", () => {
        state.metricKey = metricSelect.value;
        state.userChangedMetric = true;
        refreshAll();
    });

    scaleSelect.addEventListener("change", () => {
        state.scaleMode = scaleSelect.value;
        state.userChangedScale = true;
        refreshAll();
    });

    hideEmptyCheck.addEventListener("change", () => {
        state.hideEmpty = hideEmptyCheck.checked;
        state.hovered = null;
        tooltip.style.display = "none";
        refreshAll();
    });

    searchInput.addEventListener("input", () => {
        state.filterText = searchInput.value;
        refreshAll();
    });

    sizeRange.addEventListener("input", () => {
        state.cellSize = Number(sizeRange.value) || 22;
        drawHeatmap();
    });

    saveBtn.addEventListener("click", () => {
        if (!state.rawData) return;
        const link = document.createElement("a");
        link.download = `trolljump_heatmap_${state.metricKey}.png`;
        link.href = canvas.toDataURL("image/png");
        link.click();
    });

    canvas.addEventListener("mousemove", (e) => {
        if (!state.layout) return;
        const { x, y } = getCanvasCoords(e);
        const hit = hitTest(x, y);

        const changed =
            (hit === null) !== (state.hovered === null) ||
            (hit && state.hovered && (hit.vrIdx !== state.hovered.vrIdx || hit.cIdx !== state.hovered.cIdx));

        state.hovered = hit;
        if (changed) {
            drawHeatmap();
        }
        updateTooltip(hit, e.clientX, e.clientY);
    });

    canvas.addEventListener("mouseleave", () => {
        if (state.hovered) {
            state.hovered = null;
            drawHeatmap();
        }
        tooltip.style.display = "none";
    });

    canvas.addEventListener("pointerdown", (e) => {
        if (!state.layout) return;
        const { x, y } = getCanvasCoords(e);
        const hit = hitTest(x, y);
        if (!hit || !state.view) return;

        e.stopPropagation();
        const cellObj = state.view.cells[hit.vrIdx][hit.cIdx];
        const keyText = cellObj.raw.key || `${state.view.rows[hit.vrIdx].label}.${state.view.cols[hit.cIdx].label}`;

        if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(keyText).catch(() => {});
        }
        const prevText = statusRight.textContent;
        statusRight.textContent = `Copied: ${keyText}`;
        if (state.copyTimer) clearTimeout(state.copyTimer);
        state.copyTimer = setTimeout(() => {
            statusRight.textContent = prevText;
        }, 2000);
    });

    // Redraw cleanly when viewport dimensions change (avoiding scrollbar resize feedback loops)
    const scheduleRedraw = () => {
        if (state.rafResize) cancelAnimationFrame(state.rafResize);
        state.rafResize = requestAnimationFrame(() => {
            state.rafResize = null;
            const vw = viewport.clientWidth;
            const vh = viewport.clientHeight;
            if (vw !== state.lastViewportW || vh !== state.lastViewportH) {
                state.lastViewportW = vw;
                state.lastViewportH = vh;
                drawHeatmap();
            }
        });
    };

    const resizeObserver = new ResizeObserver(scheduleRedraw);
    resizeObserver.observe(viewport);

    // Mount as a flex-stretching ComfyUI DOM widget (no fixed height cap)
    const domWidget = node.addDOMWidget("trolljump_heatmap_canvas", "custom", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 220,
    });
    domWidget.computeLayoutSize = () => ({
        minHeight: 220,
        minWidth: 380,
    });

    const origOnResize = node.onResize;
    node.onResize = function (size) {
        if (origOnResize) origOnResize.apply(this, arguments);
        scheduleRedraw();
    };

    const origOnRemoved = node.onRemoved;
    node.onRemoved = function () {
        if (state.rafResize) cancelAnimationFrame(state.rafResize);
        resizeObserver.disconnect();
        if (origOnRemoved) origOnRemoved.apply(this, arguments);
    };

    return { loadHeatmapData };
}

// ---------------------------------------------------------------------------
// ComfyUI Extension Registration
// ---------------------------------------------------------------------------

app.registerExtension({
    name: "Trolljump.HeatmapViewer",
    async nodeCreated(node) {
        if (node.comfyClass !== "Heatmap_Viewer") return;

        const controller = createHeatmapWidget(node);

        // Set a comfortable default size for reading architecture heatmaps
        if (!node.size || node.size[0] < 540 || node.size[1] < 460) {
            node.setSize([660, 560]);
        }

        const origOnExecuted = node.onExecuted;
        node.onExecuted = function (message) {
            if (origOnExecuted) origOnExecuted.apply(this, arguments);
            const payload = message?.heatmap_data?.[0];
            if (payload) {
                controller.loadHeatmapData(payload);
            }
        };
    },
});