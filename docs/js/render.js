/**
 * High-DPI Canvas renderers for CT slice comparison, difference heatmap,
 * 1D HU line profiles, radial 2D FFT PSD / MTF curves, and HU-range fusion weights.
 */

import { effectiveConvertedMTF, sharpKernelMTF, softKernelMTF } from "./fft2d.js";
import { fusionWeightsHU } from "./phantom.js";

const COLORS = {
  sharp: "#b4432f",     // warm vermilion
  wiener: "#0f5c78",    // deep academic teal
  soft: "#334e68",      // slate blue-gray
  phantom: "#6c7a86",   // neutral muted gray
  grid: "#e3e8ee",
  axis: "#8795a1",
  text: "#1c242b",
  muted: "#52606d",
  bg: "#ffffff",
  curtain: "#f8fafc",
  crosshair: "rgba(255, 200, 75, 0.85)",
};

/**
 * Perceptually legible academic heatmap LUT (dark navy -> indigo -> magenta -> amber -> pale yellow)
 * for absolute HU difference |Sharp - Output|.
 */
function buildDiffLUT() {
  const stops = [
    [0.0, [18, 22, 42]],
    [0.25, [62, 40, 118]],
    [0.5, [152, 46, 108]],
    [0.75, [224, 116, 42]],
    [1.0, [252, 240, 168]],
  ];
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const f = (t - s0[0]) / Math.max(1e-9, s1[0] - s0[0]);
    lut[i * 3] = Math.round(s0[1][0] + (s1[1][0] - s0[1][0]) * f);
    lut[i * 3 + 1] = Math.round(s0[1][1] + (s1[1][1] - s0[1][1]) * f);
    lut[i * 3 + 2] = Math.round(s0[1][2] + (s1[1][2] - s0[1][2]) * f);
  }
  return lut;
}

const DIFF_LUT = buildDiffLUT();

/**
 * Prepare a canvas backing store scaled by devicePixelRatio and return { ctx, cssW, cssH }.
 */
export function setupHiDPICanvas(canvas, cssW, cssH) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const w = Math.max(1, Math.round(cssW));
  const h = Math.max(1, Math.round(cssH));
  const targetW = Math.round(w * dpr);
  const targetH = Math.round(h * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, cssW: w, cssH: h };
}

/**
 * Convert a Float64Array HU image to an offscreen canvas with window/level grayscale.
 */
function renderSliceToOffscreen(slice, size, winWidth, winLevel) {
  const off = document.createElement("canvas");
  off.width = size;
  off.height = size;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(size, size);
  const data = imgData.data;
  const lo = winLevel - winWidth * 0.5;
  const invW = 255 / Math.max(1, winWidth);

  for (let i = 0; i < size * size; i++) {
    let v = (slice[i] - lo) * invW;
    if (v < 0) v = 0;
    else if (v > 255) v = 255;
    const g = v | 0;
    const p = i * 4;
    data[p] = g;
    data[p + 1] = g;
    data[p + 2] = g;
    data[p + 3] = 255;
  }
  octx.putImageData(imgData, 0, 0);
  return off;
}

/**
 * Convert |a - b| to an offscreen heatmap canvas.
 */
function renderDiffToOffscreen(a, b, size, maxDiffScale) {
  const off = document.createElement("canvas");
  off.width = size;
  off.height = size;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(size, size);
  const data = imgData.data;
  const invMax = 255 / Math.max(1, maxDiffScale);

  for (let i = 0; i < size * size; i++) {
    let v = Math.abs(a[i] - b[i]) * invMax;
    if (v < 0) v = 0;
    else if (v > 255) v = 255;
    const idx = (v | 0) * 3;
    const p = i * 4;
    data[p] = DIFF_LUT[idx];
    data[p + 1] = DIFF_LUT[idx + 1];
    data[p + 2] = DIFF_LUT[idx + 2];
    data[p + 3] = 255;
  }
  octx.putImageData(imgData, 0, 0);
  return off;
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
}

function drawBadge(ctx, text, x, y, align = "left", bg = "rgba(18, 24, 30, 0.72)") {
  ctx.save();
  ctx.font = "600 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  const metrics = ctx.measureText(text);
  const padX = 7;
  const boxW = metrics.width + padX * 2;
  const boxH = 21;
  const bx = align === "right" ? x - boxW : x;
  ctx.fillStyle = bg;
  ctx.beginPath();
  drawRoundedRect(ctx, bx, y, boxW, boxH, 3);
  ctx.fill();
  ctx.fillStyle = "#f4f7f9";
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillText(text, bx + padX, y + boxH / 2 + 0.5);
  ctx.restore();
}

function drawProfileLine(ctx, x0, y0, w, h, size, orientation, index) {
  ctx.save();
  ctx.strokeStyle = COLORS.crosshair;
  ctx.lineWidth = 1.4;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  if (orientation === "h") {
    const py = y0 + ((index + 0.5) / size) * h;
    ctx.moveTo(x0, py);
    ctx.lineTo(x0 + w, py);
  } else {
    const px = x0 + ((index + 0.5) / size) * w;
    ctx.moveTo(px, y0);
    ctx.lineTo(px, y0 + h);
  }
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();
}

/**
 * Draw the main comparison viewer onto `canvas`.
 * Returns layout rects used by pointer handlers to map mouse clicks to curtain / slice coords.
 */
export function renderComparisonViewer(canvas, state, simResult, t) {
  const containerW = canvas.parentElement ? canvas.parentElement.clientWidth : 520;
  const size = simResult.size;
  const isSide = state.viewMode === "side";
  const gap = isSide ? 8 : 0;

  let cssW;
  let cssH;
  if (isSide) {
    cssW = Math.max(280, containerW);
    const panelSize = Math.floor((cssW - gap) / 2);
    cssH = panelSize;
  } else {
    cssW = Math.max(260, Math.min(containerW, 560));
    cssH = cssW;
  }

  const { ctx } = setupHiDPICanvas(canvas, cssW, cssH);
  ctx.clearRect(0, 0, cssW, cssH);
  ctx.imageSmoothingEnabled = true;

  const sharp = simResult.sharp;
  const rightData =
    state.outputTarget === "soft"
      ? simResult.softRef
      : state.outputTarget === "phantom" && simResult.phantom
        ? simResult.phantom
        : simResult.converted;

  const rightLabel =
    state.outputTarget === "soft"
      ? t.labelOutputSoft
      : state.outputTarget === "phantom" && simResult.phantom
        ? t.labelOutputPhantom
        : t.labelOutputWiener;

  const layout = {
    cssW,
    cssH,
    isSide,
    viewMode: state.viewMode,
    panels: [],
  };

  if (state.viewMode === "curtain") {
    const sharpOff = renderSliceToOffscreen(sharp, size, state.winWidth, state.winLevel);
    const rightOff = renderSliceToOffscreen(rightData, size, state.winWidth, state.winLevel);
    const splitX = Math.round(state.curtainFrac * cssW);

    // Left: Sharp
    ctx.drawImage(sharpOff, 0, 0, cssW, cssH);

    // Right: Output clipped
    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, 0, cssW - splitX, cssH);
    ctx.clip();
    ctx.drawImage(rightOff, 0, 0, cssW, cssH);
    ctx.restore();

    // Profile line overlay across full viewer
    drawProfileLine(ctx, 0, 0, cssW, cssH, size, state.profileOrientation, state.profileIndex);

    // Curtain divider line & handle
    ctx.save();
    ctx.strokeStyle = COLORS.curtain;
    ctx.lineWidth = 2;
    ctx.shadowColor = "rgba(0,0,0,0.45)";
    ctx.shadowBlur = 4;
    ctx.beginPath();
    ctx.moveTo(splitX, 0);
    ctx.lineTo(splitX, cssH);
    ctx.stroke();

    // Handle circle
    const hy = cssH * 0.5;
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "#1c242b";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(splitX, hy, 12, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Small left/right chevrons inside handle
    ctx.fillStyle = "#1c242b";
    ctx.beginPath();
    ctx.moveTo(splitX - 6, hy);
    ctx.lineTo(splitX - 2, hy - 4);
    ctx.lineTo(splitX - 2, hy + 4);
    ctx.closePath();
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(splitX + 6, hy);
    ctx.lineTo(splitX + 2, hy - 4);
    ctx.lineTo(splitX + 2, hy + 4);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    drawBadge(ctx, t.labelSharpInput, 10, 10, "left", "rgba(180, 67, 47, 0.85)");
    drawBadge(ctx, rightLabel, cssW - 10, 10, "right", "rgba(15, 92, 120, 0.88)");

    layout.panels.push({ x: 0, y: 0, w: cssW, h: cssH, size });
    layout.splitX = splitX;
  } else if (state.viewMode === "side") {
    const panelSize = cssH;
    const xRight = panelSize + gap;
    const sharpOff = renderSliceToOffscreen(sharp, size, state.winWidth, state.winLevel);
    const rightOff = renderSliceToOffscreen(rightData, size, state.winWidth, state.winLevel);

    ctx.drawImage(sharpOff, 0, 0, panelSize, panelSize);
    ctx.drawImage(rightOff, xRight, 0, panelSize, panelSize);

    drawProfileLine(ctx, 0, 0, panelSize, panelSize, size, state.profileOrientation, state.profileIndex);
    drawProfileLine(ctx, xRight, 0, panelSize, panelSize, size, state.profileOrientation, state.profileIndex);

    drawBadge(ctx, t.labelSharpInput, 8, 8, "left", "rgba(180, 67, 47, 0.85)");
    drawBadge(ctx, rightLabel, xRight + 8, 8, "left", "rgba(15, 92, 120, 0.88)");

    layout.panels.push({ x: 0, y: 0, w: panelSize, h: panelSize, size });
    layout.panels.push({ x: xRight, y: 0, w: panelSize, h: panelSize, size });
  } else {
    // Difference heatmap |Sharp - Output|
    const diffScale = state.diffScale || 220;
    const diffOff = renderDiffToOffscreen(sharp, rightData, size, diffScale);
    ctx.drawImage(diffOff, 0, 0, cssW, cssH);
    drawProfileLine(ctx, 0, 0, cssW, cssH, size, state.profileOrientation, state.profileIndex);

    drawBadge(ctx, `${t.labelDiffMap} |${t.labelSharpInput} − ${rightLabel}|`, 10, 10, "left", "rgba(18, 22, 42, 0.82)");

    // Compact horizontal colorbar at bottom right
    const barW = 128;
    const barH = 10;
    const bx = cssW - barW - 14;
    const by = cssH - 26;
    ctx.save();
    ctx.fillStyle = "rgba(18, 22, 42, 0.72)";
    ctx.beginPath();
    drawRoundedRect(ctx, bx - 8, by - 6, barW + 16, 26, 3);
    ctx.fill();
    for (let px = 0; px < barW; px++) {
      const idx = Math.round((px / (barW - 1)) * 255) * 3;
      ctx.fillStyle = `rgb(${DIFF_LUT[idx]},${DIFF_LUT[idx + 1]},${DIFF_LUT[idx + 2]})`;
      ctx.fillRect(bx + px, by, 1.5, barH);
    }
    ctx.fillStyle = "#f4f7f9";
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText("0", bx, by + barH + 2);
    ctx.textAlign = "right";
    ctx.fillText(`${diffScale} HU`, bx + barW, by + barH + 2);
    ctx.restore();

    layout.panels.push({ x: 0, y: 0, w: cssW, h: cssH, size });
  }

  return layout;
}

/**
 * Extract a 1D horizontal or vertical profile array from a 2D slice.
 */
export function extractLineProfile(slice, size, orientation, index) {
  const idx = Math.max(0, Math.min(size - 1, Math.round(index)));
  const out = new Float64Array(size);
  if (orientation === "h") {
    const off = idx * size;
    for (let x = 0; x < size; x++) out[x] = slice[off + x];
  } else {
    for (let y = 0; y < size; y++) out[y] = slice[y * size + idx];
  }
  return out;
}

/**
 * Draw 1D line profile plot (HU vs pixel position).
 */
export function renderLineProfile(canvas, state, simResult, t) {
  const cssW = Math.max(280, canvas.parentElement ? canvas.parentElement.clientWidth : 520);
  const cssH = 225;
  const { ctx } = setupHiDPICanvas(canvas, cssW, cssH);
  ctx.clearRect(0, 0, cssW, cssH);

  const size = simResult.size;
  const sharpProf = extractLineProfile(simResult.sharp, size, state.profileOrientation, state.profileIndex);
  const convProf = extractLineProfile(simResult.converted, size, state.profileOrientation, state.profileIndex);
  const softProf = simResult.phantom ? extractLineProfile(simResult.softRef, size, state.profileOrientation, state.profileIndex) : null;

  let yMin = Infinity;
  let yMax = -Infinity;
  let maxEdgeDelta = 0;
  let sharpPeak = -Infinity;
  let softPeak = -Infinity;

  for (let i = 0; i < size; i++) {
    const s = sharpProf[i];
    const c = convProf[i];
    if (s < yMin) yMin = s;
    if (s > yMax) yMax = s;
    if (c < yMin) yMin = c;
    if (c > yMax) yMax = c;
    if (s > sharpPeak) sharpPeak = s;
    if (softProf) {
      const r = softProf[i];
      if (r < yMin) yMin = r;
      if (r > yMax) yMax = r;
      if (r > softPeak) softPeak = r;
      const d = Math.abs(s - r);
      if (d > maxEdgeDelta) maxEdgeDelta = d;
    } else {
      if (c > softPeak) softPeak = c;
      const d = Math.abs(s - c);
      if (d > maxEdgeDelta) maxEdgeDelta = d;
    }
  }

  const span = Math.max(80, yMax - yMin);
  yMin -= span * 0.08;
  yMax += span * 0.08;

  const pad = { top: 14, right: 16, bottom: 34, left: 56 };
  const pw = cssW - pad.left - pad.right;
  const ph = cssH - pad.top - pad.bottom;

  const mapX = (i) => pad.left + (i / (size - 1)) * pw;
  const mapY = (v) => pad.top + (1 - (v - yMin) / (yMax - yMin)) * ph;

  // Grid & Y ticks
  ctx.save();
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textBaseline = "middle";
  const yTicks = 5;
  for (let k = 0; k <= yTicks; k++) {
    const val = yMin + (k / yTicks) * (yMax - yMin);
    const py = mapY(val);
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + pw, py);
    ctx.stroke();

    ctx.fillStyle = COLORS.muted;
    ctx.textAlign = "right";
    ctx.fillText(Math.round(val).toString(), pad.left - 7, py);
  }

  // X ticks
  ctx.textBaseline = "top";
  ctx.textAlign = "center";
  const xStep = size <= 128 ? 32 : 64;
  for (let x = 0; x <= size; x += xStep) {
    const px = mapX(Math.min(x, size - 1));
    ctx.strokeStyle = COLORS.grid;
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, pad.top + ph);
    ctx.stroke();
    ctx.fillStyle = COLORS.muted;
    ctx.fillText(String(x), px, pad.top + ph + 5);
  }

  // Plot border
  ctx.strokeStyle = COLORS.axis;
  ctx.lineWidth = 1;
  ctx.strokeRect(pad.left, pad.top, pw, ph);

  // Reference zero line if visible
  if (yMin < 0 && yMax > 0) {
    const zy = mapY(0);
    ctx.strokeStyle = "rgba(82, 96, 109, 0.35)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(pad.left, zy);
    ctx.lineTo(pad.left + pw, zy);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function strokeSeries(arr, color, width, dash = []) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < size; i++) {
      const px = mapX(i);
      const py = mapY(arr[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  if (softProf) {
    strokeSeries(softProf, COLORS.soft, 1.5, [5, 3]);
  }
  strokeSeries(sharpProf, COLORS.sharp, 1.45);
  strokeSeries(convProf, COLORS.wiener, 1.85);

  // Axis labels
  ctx.font = "11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(t.profileAxisX, pad.left + pw / 2, cssH - 2);

  ctx.save();
  ctx.translate(14, pad.top + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText(simResult.phantom ? t.profileAxisY : t.profileAxisYPseudo, 0, -2);
  ctx.restore();
  ctx.restore();

  return { maxEdgeDelta, sharpPeak, softPeak };
}

/**
 * Draw Radial 2D FFT Power Spectrum (log10 PSD) chart.
 */
export function renderPowerSpectrum(canvas, spectra, t) {
  const cssW = Math.max(280, canvas.parentElement ? canvas.parentElement.clientWidth : 520);
  const cssH = 225;
  const { ctx } = setupHiDPICanvas(canvas, cssW, cssH);
  ctx.clearRect(0, 0, cssW, cssH);

  const eps = 1e-6;
  const series = [
    { data: spectra.sharp, color: COLORS.sharp, width: 1.7, dash: [] },
    { data: spectra.converted, color: COLORS.wiener, width: 2.0, dash: [] },
  ];
  if (spectra.softRef) {
    series.push({ data: spectra.softRef, color: COLORS.soft, width: 1.5, dash: [5, 3] });
  }
  if (spectra.phantom) {
    series.push({ data: spectra.phantom, color: COLORS.phantom, width: 1.2, dash: [2, 3] });
  }

  let yMin = Infinity;
  let yMax = -Infinity;
  for (const s of series) {
    const p = s.data.power;
    for (let i = 0; i < p.length; i++) {
      const lv = Math.log10(Math.max(eps, p[i]));
      if (lv < yMin) yMin = lv;
      if (lv > yMax) yMax = lv;
    }
  }
  yMin = Math.floor(yMin * 2) / 2;
  yMax = Math.ceil(yMax * 2) / 2;
  if (yMax - yMin < 1) {
    yMin -= 0.5;
    yMax += 0.5;
  }

  const pad = { top: 14, right: 16, bottom: 34, left: 56 };
  const pw = cssW - pad.left - pad.right;
  const ph = cssH - pad.top - pad.bottom;

  const mapX = (r) => pad.left + (r / 0.5) * pw;
  const mapY = (lv) => pad.top + (1 - (lv - yMin) / (yMax - yMin)) * ph;

  ctx.save();
  // Shade mid-high frequency band where sharp noise / edge enhancement dominates
  ctx.fillStyle = "rgba(180, 67, 47, 0.055)";
  ctx.fillRect(mapX(0.15), pad.top, mapX(0.40) - mapX(0.15), ph);

  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textBaseline = "middle";
  const stepY = Math.max(1, Math.round((yMax - yMin) / 5));
  for (let val = Math.ceil(yMin); val <= yMax; val += stepY) {
    const py = mapY(val);
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + pw, py);
    ctx.stroke();

    ctx.fillStyle = COLORS.muted;
    ctx.textAlign = "right";
    ctx.fillText(`10^${val}`, pad.left - 6, py);
  }

  ctx.textBaseline = "top";
  ctx.textAlign = "center";
  for (let f = 0; f <= 0.5001; f += 0.1) {
    const px = mapX(f);
    ctx.strokeStyle = COLORS.grid;
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, pad.top + ph);
    ctx.stroke();
    ctx.fillStyle = COLORS.muted;
    ctx.fillText(f.toFixed(1), px, pad.top + ph + 5);
  }

  ctx.strokeStyle = COLORS.axis;
  ctx.strokeRect(pad.left, pad.top, pw, ph);

  for (const s of series) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width;
    ctx.setLineDash(s.dash);
    ctx.beginPath();
    const { freq, power } = s.data;
    for (let i = 0; i < freq.length; i++) {
      const px = mapX(freq[i]);
      const py = mapY(Math.log10(Math.max(eps, power[i])));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }
  ctx.setLineDash([]);

  ctx.font = "11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(t.specAxisX, pad.left + pw / 2, cssH - 2);

  ctx.save();
  ctx.translate(14, pad.top + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText(t.specAxisYPsd, 0, -2);
  ctx.restore();
  ctx.restore();
}

/**
 * Draw theoretical & effective radial MTF curves: H_sharp(r), H_soft(r), and H_eff(r).
 */
export function renderMTFChart(canvas, params, t) {
  const cssW = Math.max(280, canvas.parentElement ? canvas.parentElement.clientWidth : 520);
  const cssH = 225;
  const { ctx } = setupHiDPICanvas(canvas, cssW, cssH);
  ctx.clearRect(0, 0, cssW, cssH);

  const samples = 128;
  let yMax = 1.4;
  const rArr = new Float64Array(samples);
  const hsArr = new Float64Array(samples);
  const hsoftArr = new Float64Array(samples);
  const heffArr = new Float64Array(samples);

  for (let i = 0; i < samples; i++) {
    const r = (i / (samples - 1)) * 0.5;
    rArr[i] = r;
    const hs = sharpKernelMTF(r, params.sharpGain);
    const hsoft = softKernelMTF(r, params.sigmaSoft);
    const heff = effectiveConvertedMTF(r, params.sharpGain, params.sigmaSoft, params.wienerLambda);
    hsArr[i] = hs;
    hsoftArr[i] = hsoft;
    heffArr[i] = heff;
    if (hs > yMax) yMax = hs;
  }
  yMax = Math.ceil(yMax * 2) / 2 + 0.1;

  const pad = { top: 14, right: 16, bottom: 34, left: 56 };
  const pw = cssW - pad.left - pad.right;
  const ph = cssH - pad.top - pad.bottom;

  const mapX = (r) => pad.left + (r / 0.5) * pw;
  const mapY = (v) => pad.top + (1 - v / yMax) * ph;

  ctx.save();
  ctx.fillStyle = "rgba(180, 67, 47, 0.055)";
  ctx.fillRect(mapX(0.15), pad.top, mapX(0.40) - mapX(0.15), ph);

  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textBaseline = "middle";
  for (let v = 0; v <= yMax + 0.001; v += 0.5) {
    const py = mapY(v);
    ctx.strokeStyle = COLORS.grid;
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + pw, py);
    ctx.stroke();

    ctx.fillStyle = COLORS.muted;
    ctx.textAlign = "right";
    ctx.fillText(v.toFixed(1), pad.left - 7, py);
  }

  ctx.textBaseline = "top";
  ctx.textAlign = "center";
  for (let f = 0; f <= 0.5001; f += 0.1) {
    const px = mapX(f);
    ctx.strokeStyle = COLORS.grid;
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, pad.top + ph);
    ctx.stroke();
    ctx.fillStyle = COLORS.muted;
    ctx.fillText(f.toFixed(1), px, pad.top + ph + 5);
  }

  // Unity gain line
  const unityY = mapY(1.0);
  ctx.strokeStyle = "rgba(82, 96, 109, 0.4)";
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(pad.left, unityY);
  ctx.lineTo(pad.left + pw, unityY);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.strokeStyle = COLORS.axis;
  ctx.strokeRect(pad.left, pad.top, pw, ph);

  function drawCurve(arr, color, width, dash = []) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < samples; i++) {
      const px = mapX(rArr[i]);
      const py = mapY(arr[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  drawCurve(hsArr, COLORS.sharp, 1.85);
  drawCurve(hsoftArr, COLORS.soft, 1.65, [5, 3]);
  drawCurve(heffArr, COLORS.wiener, 2.0);

  ctx.font = "11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(t.specAxisX, pad.left + pw / 2, cssH - 2);

  ctx.save();
  ctx.translate(14, pad.top + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText(t.specAxisYMtf, 0, -2);
  ctx.restore();
  ctx.restore();
}

/**
 * Draw the exact HU-range fusion weighting curve from ct_kernel_conversion/fusion.py.
 */
export function renderFusionCurve(canvas, t) {
  const cssW = Math.max(260, canvas.parentElement ? canvas.parentElement.clientWidth : 460);
  const cssH = 148;
  const { ctx } = setupHiDPICanvas(canvas, cssW, cssH);
  ctx.clearRect(0, 0, cssW, cssH);

  const huMin = -450;
  const huMax = 450;
  const pad = { top: 14, right: 16, bottom: 28, left: 46 };
  const pw = cssW - pad.left - pad.right;
  const ph = cssH - pad.top - pad.bottom;

  const mapX = (hu) => pad.left + ((hu - huMin) / (huMax - huMin)) * pw;
  const mapY = (w) => pad.top + (1 - w) * ph;

  ctx.save();
  // Highlight partial-dominant zone [-200, 200]
  ctx.fillStyle = "rgba(15, 92, 120, 0.07)";
  ctx.fillRect(mapX(-200), pad.top, mapX(200) - mapX(-200), ph);

  ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textBaseline = "middle";
  for (const w of [0, 0.5, 1]) {
    const py = mapY(w);
    ctx.strokeStyle = COLORS.grid;
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + pw, py);
    ctx.stroke();
    ctx.fillStyle = COLORS.muted;
    ctx.textAlign = "right";
    ctx.fillText(w.toFixed(1), pad.left - 6, py);
  }

  ctx.textBaseline = "top";
  ctx.textAlign = "center";
  for (const hu of [-400, -230, -200, -170, 0, 170, 200, 230, 400]) {
    if (cssW < 420 && (hu === -230 || hu === -170 || hu === 170 || hu === 230)) continue;
    const px = mapX(hu);
    ctx.strokeStyle = COLORS.grid;
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, pad.top + ph);
    ctx.stroke();
    ctx.fillStyle = COLORS.muted;
    ctx.fillText(String(hu), px, pad.top + ph + 4);
  }

  ctx.strokeStyle = COLORS.axis;
  ctx.strokeRect(pad.left, pad.top, pw, ph);

  const steps = 180;
  // w_full
  ctx.strokeStyle = COLORS.sharp;
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  for (let i = 0; i <= steps; i++) {
    const hu = huMin + (i / steps) * (huMax - huMin);
    const { wFull } = fusionWeightsHU(hu, -200, 200, 30);
    const px = mapX(hu);
    const py = mapY(wFull);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();

  // w_partial
  ctx.strokeStyle = COLORS.wiener;
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  for (let i = 0; i <= steps; i++) {
    const hu = huMin + (i / steps) * (huMax - huMin);
    const { wPartial } = fusionWeightsHU(hu, -200, 200, 30);
    const px = mapX(hu);
    const py = mapY(wPartial);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();

  ctx.font = "10.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "bottom";
  ctx.fillText("HU", cssW - 4, cssH - 4);
  ctx.restore();
}
