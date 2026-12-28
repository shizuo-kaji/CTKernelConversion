/**
 * Main ES2022 controller for CTKernelConversion interactive web demo.
 * Runs 100% locally in the browser with zero backend or image uploads.
 */

import { radialPowerSpectrum } from "./fft2d.js";
import { TRANSLATIONS } from "./i18n.js";
import {
  computeMetrics,
  CTKernelSimulator,
  PHANTOM_LANDMARKS,
  PHANTOM_SIZE,
} from "./phantom.js";
import {
  renderComparisonViewer,
  renderFusionCurve,
  renderLineProfile,
  renderMTFChart,
  renderPowerSpectrum,
} from "./render.js";

const WINDOW_PRESETS = {
  lung: { width: 1500, level: -600 },
  mediastinum: { width: 400, level: 40 },
  full: { width: 2600, level: 200 },
  gray: { width: 2000, level: 0 },
};

const ALLOWED_IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);

const simulator = new CTKernelSimulator(PHANTOM_SIZE);

const state = {
  lang: "en",
  viewMode: "curtain",      // "curtain" | "side" | "diff"
  outputTarget: "wiener",   // "wiener" | "soft" | "phantom"
  windowPreset: "lung",
  winWidth: 1500,
  winLevel: -600,
  diffScale: 220,
  curtainFrac: 0.5,

  sharpGain: 1.15,
  noiseHU: 35,
  sigmaSoft: 0.20,
  wienerLambda: 0.08,

  profileOrientation: "h",
  profileIndex: PHANTOM_LANDMARKS.rib.index,
  specTab: "psd",           // "psd" | "mtf"
  hannWindow: true,

  externalSlice: null,      // Float64Array | null
  externalName: "",
  externalDims: "",
};

let simResult = null;
let spectraCache = null;
let viewerLayout = null;
let dragMode = null;        // "curtain" | "profile" | null
let rafPending = false;
let needsRecompute = true;
let needsSpectra = true;

function getEl(id) {
  return document.getElementById(id);
}

function tDict() {
  return TRANSLATIONS[state.lang] || TRANSLATIONS.en;
}

function applyTranslations() {
  const t = tDict();
  document.documentElement.lang = state.lang;
  document.title = t.pageTitle;

  const nodes = document.querySelectorAll("[data-i18n]");
  for (const el of nodes) {
    const key = el.getAttribute("data-i18n");
    if (key && Object.prototype.hasOwnProperty.call(t, key)) {
      el.textContent = t[key];
    }
  }

  const langBtnEn = getEl("lang-en");
  const langBtnJa = getEl("lang-ja");
  if (langBtnEn && langBtnJa) {
    langBtnEn.classList.toggle("active", state.lang === "en");
    langBtnJa.classList.toggle("active", state.lang === "ja");
    langBtnEn.setAttribute("aria-pressed", String(state.lang === "en"));
    langBtnJa.setAttribute("aria-pressed", String(state.lang === "ja"));
  }

  updateLegendTexts();
  updateStatusBanner();
}

function updateLegendTexts() {
  const t = tDict();
  const legendProfile = getEl("profile-legend");
  if (legendProfile) {
    const items = [
      { cls: "swatch-sharp", label: t.legendSharp },
      { cls: "swatch-wiener", label: t.legendWiener },
    ];
    if (!state.externalSlice) {
      items.push({ cls: "swatch-soft", label: t.legendSoft });
    }
    fillLegend(legendProfile, items);
  }

  const legendSpec = getEl("spec-legend");
  if (legendSpec) {
    if (state.specTab === "psd") {
      const items = [
        { cls: "swatch-sharp", label: t.legendSharp },
        { cls: "swatch-wiener", label: t.legendWiener },
      ];
      if (!state.externalSlice) {
        items.push({ cls: "swatch-soft", label: t.legendSoft });
        items.push({ cls: "swatch-phantom", label: t.legendPhantom });
      }
      fillLegend(legendSpec, items);
    } else {
      fillLegend(legendSpec, [
        { cls: "swatch-sharp", label: "H_sharp(r)" },
        { cls: "swatch-soft", label: "H_soft(r)" },
        { cls: "swatch-wiener", label: t.legendEff },
      ]);
    }
  }

  const specNote = getEl("spec-note");
  if (specNote) {
    specNote.textContent = state.specTab === "psd" ? t.specNote : t.mtfNote;
  }
}

function fillLegend(container, items) {
  container.textContent = "";
  for (const item of items) {
    const span = document.createElement("span");
    span.className = "legend-item";
    const sw = document.createElement("span");
    sw.className = `legend-swatch ${item.cls}`;
    const txt = document.createTextNode(item.label);
    span.appendChild(sw);
    span.appendChild(txt);
    container.appendChild(span);
  }
}

function updateStatusBanner() {
  const t = tDict();
  const extBanner = getEl("external-banner");
  const extName = getEl("external-name");
  const targetPhantomBtn = getEl("target-phantom");
  const targetSoftBtn = getEl("target-soft");
  const noiseGroup = getEl("noise-control-group");
  const metricsHeading = getEl("metrics-heading");
  const metricsNote = getEl("metrics-note");
  const metricsLambdaNote = getEl("metrics-lambda-note");
  const sharpRowLabel = getEl("metric-row-sharp-label");
  const convRow = getEl("metric-row-conv");
  const cleanRow = getEl("metric-row-clean");
  const windowGrayBtn = getEl("window-gray");
  const profOvershootLabel = getEl("prof-overshoot-label");
  const profPeakSoftLabel = getEl("prof-peak-soft-label");

  const isExt = Boolean(state.externalSlice);
  if (extBanner) extBanner.hidden = !isExt;
  if (extName) {
    const meta = state.externalDims ? ` (${state.externalDims})` : "";
    extName.textContent = state.externalName ? `${t.labelExternalLoaded}: ${state.externalName}${meta}` : "";
  }

  if (targetPhantomBtn) {
    targetPhantomBtn.disabled = isExt;
    if (isExt && state.outputTarget === "phantom") {
      state.outputTarget = "wiener";
    }
  }
  if (targetSoftBtn) {
    targetSoftBtn.disabled = isExt;
    if (isExt && state.outputTarget === "soft") {
      state.outputTarget = "wiener";
    }
  }
  if (windowGrayBtn) {
    windowGrayBtn.hidden = !isExt;
  }
  if (noiseGroup) {
    noiseGroup.classList.toggle("control-disabled", isExt);
  }
  const noiseSlider = getEl("slider-noise");
  if (noiseSlider) noiseSlider.disabled = isExt;

  if (metricsHeading) {
    metricsHeading.textContent = isExt ? t.metricsHeadingExternal : t.metricsHeading;
  }
  if (metricsNote) {
    metricsNote.hidden = !isExt;
  }
  if (metricsLambdaNote) {
    metricsLambdaNote.hidden = isExt;
  }
  if (sharpRowLabel) {
    sharpRowLabel.textContent = isExt ? t.metricSharpVsInput : t.metricSharpVsSoft;
  }
  if (convRow) {
    convRow.hidden = isExt;
  }
  if (cleanRow) {
    cleanRow.hidden = isExt;
  }
  if (profOvershootLabel) {
    profOvershootLabel.textContent = isExt ? t.profileOvershootExt : t.profileOvershoot;
  }
  if (profPeakSoftLabel) {
    profPeakSoftLabel.textContent = isExt ? t.profilePeakFiltered : t.profilePeakSoft;
  }

  syncActiveButtons();
}

function syncActiveButtons() {
  document.querySelectorAll("[data-view]").forEach((btn) => {
    const active = btn.getAttribute("data-view") === state.viewMode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  document.querySelectorAll("[data-target]").forEach((btn) => {
    const active = btn.getAttribute("data-target") === state.outputTarget;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  document.querySelectorAll("[data-window]").forEach((btn) => {
    const active = btn.getAttribute("data-window") === state.windowPreset;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  document.querySelectorAll("[data-orient]").forEach((btn) => {
    const active = btn.getAttribute("data-orient") === state.profileOrientation;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  document.querySelectorAll("[data-spec-tab]").forEach((btn) => {
    const active = btn.getAttribute("data-spec-tab") === state.specTab;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  const diffScaleGroup = getEl("diff-scale-group");
  if (diffScaleGroup) {
    diffScaleGroup.hidden = state.viewMode !== "diff";
  }
}

function recomputeIfNeeded() {
  if (needsRecompute) {
    if (state.externalSlice) {
      simResult = simulator.filterExternalSlice(state.externalSlice, {
        sharpGain: state.sharpGain,
        sigmaSoft: state.sigmaSoft,
        wienerLambda: state.wienerLambda,
        mode: "wiener",
      });
    } else {
      simResult = simulator.simulate({
        sharpGain: state.sharpGain,
        noiseHU: state.noiseHU,
        sigmaSoft: state.sigmaSoft,
        wienerLambda: state.wienerLambda,
      });
    }
    needsRecompute = false;
    needsSpectra = true;
  }

  if (needsSpectra && simResult) {
    const opts = { numBins: 96, subtractMean: true, hannWindow: state.hannWindow };
    spectraCache = {
      sharp: radialPowerSpectrum(simResult.sharp, simResult.size, simResult.size, opts),
      converted: radialPowerSpectrum(simResult.converted, simResult.size, simResult.size, opts),
      softRef: simResult.phantom ? radialPowerSpectrum(simResult.softRef, simResult.size, simResult.size, opts) : null,
      phantom: simResult.phantom ? radialPowerSpectrum(simResult.phantom, simResult.size, simResult.size, opts) : null,
    };
    needsSpectra = false;
  }
}

function updateMetricsDisplay(profStats) {
  if (!simResult) return;
  const fmt = (v) => (Number.isFinite(v) ? `${v.toFixed(2)} HU` : "—");
  const isExt = Boolean(state.externalSlice);

  if (isExt) {
    const m = computeMetrics(simResult.converted, simResult.sharp, -1000, 1000);
    setText("m-sharp-mae-all", fmt(m.maeAll));
    setText("m-sharp-mae-mid", fmt(m.maeMid));
    setText("m-sharp-rmse", fmt(m.rmseAll));
    setText("m-sharp-max", fmt(m.maxAbs));
  } else {
    const mSharp = computeMetrics(simResult.sharp, simResult.softRef);
    const mConv = computeMetrics(simResult.converted, simResult.softRef);
    setText("m-sharp-mae-all", fmt(mSharp.maeAll));
    setText("m-sharp-mae-mid", fmt(mSharp.maeMid));
    setText("m-sharp-rmse", fmt(mSharp.rmseAll));
    setText("m-sharp-max", fmt(mSharp.maxAbs));

    setText("m-conv-mae-all", fmt(mConv.maeAll));
    setText("m-conv-mae-mid", fmt(mConv.maeMid));
    setText("m-conv-rmse", fmt(mConv.rmseAll));
    setText("m-conv-max", fmt(mConv.maxAbs));

    if (simResult.softClean) {
      const mClean = computeMetrics(simResult.converted, simResult.softClean);
      setText("m-clean-mae-all", fmt(mClean.maeAll));
      setText("m-clean-mae-mid", fmt(mClean.maeMid));
      setText("m-clean-rmse", fmt(mClean.rmseAll));
      setText("m-clean-max", fmt(mClean.maxAbs));
    }
  }

  if (profStats) {
    setText("prof-overshoot-val", `${profStats.maxEdgeDelta.toFixed(1)} HU`);
    setText("prof-peak-sharp-val", `${Math.round(profStats.sharpPeak)} HU`);
    setText("prof-peak-soft-val", `${Math.round(profStats.softPeak)} HU`);
  }
}

function setText(id, value) {
  const el = getEl(id);
  if (el) el.textContent = value;
}

function updateSliderReadouts() {
  const t = tDict();
  setText("val-sharp-gain", state.sharpGain.toFixed(2));
  setText("val-noise", `${state.noiseHU} HU`);
  setText("val-sigma-soft", `${state.sigmaSoft.toFixed(2)} ${t.cyclesPerPx}`);
  setText("val-lambda", state.wienerLambda.toFixed(3));
  setText("val-diff-scale", `${state.diffScale} HU`);
  setText("val-profile-pos", `${Math.round(state.profileIndex)} px`);
}

function drawAll() {
  rafPending = false;
  recomputeIfNeeded();
  const t = tDict();

  updateSliderReadouts();
  const viewerCanvas = getEl("viewer-canvas");
  if (viewerCanvas && simResult) {
    viewerLayout = renderComparisonViewer(viewerCanvas, state, simResult, t);
  }

  const profileCanvas = getEl("profile-canvas");
  let profStats = null;
  if (profileCanvas && simResult) {
    profStats = renderLineProfile(profileCanvas, state, simResult, t);
  }

  const specCanvas = getEl("spectrum-canvas");
  if (specCanvas && spectraCache) {
    if (state.specTab === "psd") {
      renderPowerSpectrum(specCanvas, spectraCache, t);
    } else {
      renderMTFChart(specCanvas, state, t);
    }
  }

  const fusionCanvas = getEl("fusion-canvas");
  if (fusionCanvas) {
    renderFusionCurve(fusionCanvas, t);
  }

  updateMetricsDisplay(profStats);
}

function scheduleRender(recompute = false, spectra = false) {
  if (recompute) needsRecompute = true;
  if (spectra) needsSpectra = true;
  if (!rafPending) {
    rafPending = true;
    requestAnimationFrame(drawAll);
  }
}

function pointerPosInCanvas(canvas, ev) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ev.clientX - rect.left,
    y: ev.clientY - rect.top,
  };
}

function updateProfileFromPointer(pos) {
  if (!viewerLayout || viewerLayout.panels.length === 0) return;
  let panel = viewerLayout.panels[0];
  for (const p of viewerLayout.panels) {
    if (pos.x >= p.x && pos.x <= p.x + p.w) {
      panel = p;
      break;
    }
  }
  if (state.profileOrientation === "h") {
    const frac = Math.max(0, Math.min(1, (pos.y - panel.y) / panel.h));
    state.profileIndex = Math.round(frac * (panel.size - 1));
  } else {
    const frac = Math.max(0, Math.min(1, (pos.x - panel.x) / panel.w));
    state.profileIndex = Math.round(frac * (panel.size - 1));
  }
  const posSlider = getEl("slider-profile-pos");
  if (posSlider) posSlider.value = String(state.profileIndex);
  scheduleRender(false, false);
}

function bindViewerPointerEvents() {
  const canvas = getEl("viewer-canvas");
  if (!canvas) return;

  canvas.addEventListener("pointerdown", (ev) => {
    if (!viewerLayout) return;
    const pos = pointerPosInCanvas(canvas, ev);
    if (state.viewMode === "curtain" && typeof viewerLayout.splitX === "number") {
      if (Math.abs(pos.x - viewerLayout.splitX) <= 18) {
        dragMode = "curtain";
        canvas.setPointerCapture(ev.pointerId);
        return;
      }
    }
    dragMode = "profile";
    canvas.setPointerCapture(ev.pointerId);
    updateProfileFromPointer(pos);
  });

  canvas.addEventListener("pointermove", (ev) => {
    if (!viewerLayout) return;
    const pos = pointerPosInCanvas(canvas, ev);

    if (dragMode === "curtain") {
      state.curtainFrac = Math.max(0.02, Math.min(0.98, pos.x / viewerLayout.cssW));
      scheduleRender(false, false);
      return;
    }
    if (dragMode === "profile") {
      updateProfileFromPointer(pos);
      return;
    }

    if (state.viewMode === "curtain" && typeof viewerLayout.splitX === "number") {
      canvas.style.cursor = Math.abs(pos.x - viewerLayout.splitX) <= 16 ? "ew-resize" : "crosshair";
    } else {
      canvas.style.cursor = "crosshair";
    }
  });

  const endDrag = (ev) => {
    if (dragMode !== null) {
      dragMode = null;
      if (canvas.hasPointerCapture(ev.pointerId)) {
        canvas.releasePointerCapture(ev.pointerId);
      }
    }
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
}

function loadLocalImageFile(file) {
  const errEl = getEl("drop-error");
  if (errEl) errEl.hidden = true;

  if (!file || !ALLOWED_IMAGE_TYPES.has(file.type)) {
    if (errEl) {
      errEl.textContent = tDict().dropInvalid;
      errEl.hidden = false;
    }
    return;
  }

  const objectUrl = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(objectUrl);
    const size = PHANTOM_SIZE;
    const off = document.createElement("canvas");
    off.width = size;
    off.height = size;
    const ctx = off.getContext("2d");

    // Center-crop square fit to preserve aspect ratio
    const s = Math.min(img.naturalWidth, img.naturalHeight);
    const sx = (img.naturalWidth - s) * 0.5;
    const sy = (img.naturalHeight - s) * 0.5;
    ctx.drawImage(img, sx, sy, s, s, 0, 0, size, size);

    const pixels = ctx.getImageData(0, 0, size, size).data;
    const slice = new Float64Array(size * size);
    for (let i = 0; i < size * size; i++) {
      const p = i * 4;
      const lum = 0.2126 * pixels[p] + 0.7152 * pixels[p + 1] + 0.0722 * pixels[p + 2];
      // Map [0, 255] linearly to pseudo-HU [-1000, 1000]
      slice[i] = (lum / 255) * 2000 - 1000;
    }

    state.externalSlice = slice;
    state.externalName = file.name.slice(0, 80);
    state.externalDims = `${img.naturalWidth}×${img.naturalHeight} → ${size}×${size}`;
    state.windowPreset = "gray";
    state.winWidth = WINDOW_PRESETS.gray.width;
    state.winLevel = WINDOW_PRESETS.gray.level;
    state.outputTarget = "wiener";
    updateStatusBanner();
    updateLegendTexts();
    scheduleRender(true, true);
  };
  img.onerror = () => {
    URL.revokeObjectURL(objectUrl);
    if (errEl) {
      errEl.textContent = tDict().dropInvalid;
      errEl.hidden = false;
    }
  };
  img.src = objectUrl;
}

function bindControls() {
  getEl("lang-en")?.addEventListener("click", () => {
    state.lang = "en";
    applyTranslations();
    scheduleRender(false, false);
  });
  getEl("lang-ja")?.addEventListener("click", () => {
    state.lang = "ja";
    applyTranslations();
    scheduleRender(false, false);
  });

  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.viewMode = btn.getAttribute("data-view");
      syncActiveButtons();
      scheduleRender(false, false);
    });
  });

  document.querySelectorAll("[data-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-target");
      if (state.externalSlice && target !== "wiener") return;
      state.outputTarget = target;
      syncActiveButtons();
      scheduleRender(false, false);
    });
  });

  document.querySelectorAll("[data-window]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-window");
      const preset = WINDOW_PRESETS[key];
      if (!preset) return;
      state.windowPreset = key;
      state.winWidth = preset.width;
      state.winLevel = preset.level;
      syncActiveButtons();
      scheduleRender(false, false);
    });
  });

  document.querySelectorAll("[data-orient]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.profileOrientation = btn.getAttribute("data-orient");
      syncActiveButtons();
      scheduleRender(false, false);
    });
  });

  document.querySelectorAll("[data-landmark]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-landmark");
      const lm = PHANTOM_LANDMARKS[key];
      if (!lm) return;
      state.profileOrientation = lm.orientation;
      state.profileIndex = lm.index;
      const posSlider = getEl("slider-profile-pos");
      if (posSlider) posSlider.value = String(lm.index);
      syncActiveButtons();
      scheduleRender(false, false);
    });
  });

  document.querySelectorAll("[data-spec-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.specTab = btn.getAttribute("data-spec-tab");
      syncActiveButtons();
      updateLegendTexts();
      scheduleRender(false, false);
    });
  });

  const bindRange = (id, handler) => {
    const el = getEl(id);
    if (!el) return;
    el.addEventListener("input", () => handler(Number.parseFloat(el.value)));
  };

  bindRange("slider-sharp-gain", (v) => {
    state.sharpGain = v;
    scheduleRender(true, true);
  });
  bindRange("slider-noise", (v) => {
    state.noiseHU = v;
    scheduleRender(true, true);
  });
  bindRange("slider-sigma-soft", (v) => {
    state.sigmaSoft = v;
    scheduleRender(true, true);
  });
  bindRange("slider-lambda", (v) => {
    state.wienerLambda = v;
    scheduleRender(true, true);
  });
  bindRange("slider-diff-scale", (v) => {
    state.diffScale = v;
    scheduleRender(false, false);
  });
  bindRange("slider-profile-pos", (v) => {
    state.profileIndex = Math.round(v);
    scheduleRender(false, false);
  });

  getEl("chk-hann")?.addEventListener("change", (ev) => {
    state.hannWindow = Boolean(ev.target.checked);
    scheduleRender(false, true);
  });

  getEl("btn-reset-phantom")?.addEventListener("click", () => {
    state.externalSlice = null;
    state.externalName = "";
    state.externalDims = "";
    state.windowPreset = "lung";
    state.winWidth = WINDOW_PRESETS.lung.width;
    state.winLevel = WINDOW_PRESETS.lung.level;
    const fileInput = getEl("file-input");
    if (fileInput) fileInput.value = "";
    updateStatusBanner();
    updateLegendTexts();
    scheduleRender(true, true);
  });

  // Drag & drop + file picker
  const dropZone = getEl("drop-zone");
  const fileInput = getEl("file-input");
  if (dropZone && fileInput) {
    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];
      if (file) loadLocalImageFile(file);
    });
    dropZone.addEventListener("dragover", (ev) => {
      ev.preventDefault();
      dropZone.classList.add("drag-over");
    });
    dropZone.addEventListener("dragleave", () => {
      dropZone.classList.remove("drag-over");
    });
    dropZone.addEventListener("drop", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      dropZone.classList.remove("drag-over");
      const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
      if (file) loadLocalImageFile(file);
    });
  }

  window.addEventListener("dragover", (ev) => {
    ev.preventDefault();
  });
  window.addEventListener("drop", (ev) => {
    ev.preventDefault();
    const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (file) loadLocalImageFile(file);
  });

  window.addEventListener("resize", () => scheduleRender(false, false));
}

function init() {
  bindControls();
  bindViewerPointerEvents();
  applyTranslations();
  scheduleRender(true, true);
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
