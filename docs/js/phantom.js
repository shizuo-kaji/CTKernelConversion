/**
 * Deterministic 100% synthetic 2D chest CT phantom generator in Hounsfield Units (HU)
 * and forward simulation of sharp-kernel, soft-kernel, and Wiener-matched reconstructions.
 *
 * Strictly synthetic — zero patient or clinical CT data.
 */

import {
  buildRadialFreqGrid,
  irfft2d,
  rfft2d,
  sharpKernelMTF,
  softKernelMTF,
  wienerMatchFilter,
} from "./fft2d.js";

export const PHANTOM_SIZE = 256;

/**
 * Deterministic Mulberry32 PRNG.
 */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Smooth step function over signed distance (anti-aliasing transition).
 */
function smoothCoverage(dist, width = 0.65) {
  if (dist <= -width) return 1;
  if (dist >= width) return 0;
  const t = (dist + width) / (2 * width);
  return 1 - t * t * (3 - 2 * t);
}

/**
 * Approximate signed distance to an axis-aligned or rotated ellipse (in pixel units).
 */
function ellipseSDF(x, y, cx, cy, rx, ry, angleRad = 0) {
  let dx = x - cx;
  let dy = y - cy;
  if (angleRad !== 0) {
    const c = Math.cos(-angleRad);
    const s = Math.sin(-angleRad);
    const nx = dx * c - dy * s;
    const ny = dx * s + dy * c;
    dx = nx;
    dy = ny;
  }
  const ex = dx / rx;
  const ey = dy / ry;
  const norm = Math.hypot(ex, ey);
  if (norm === 0) return -Math.min(rx, ry);
  const gradLen = Math.hypot(dx / (rx * rx), dy / (ry * ry));
  return (norm - 1) * (norm / Math.max(gradLen, 1e-9));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

/**
 * Anatomical landmarks for quick 1D profile inspection (in 256x256 coordinates).
 */
export const PHANTOM_LANDMARKS = {
  rib: { orientation: "h", index: 166, labelKey: "landmarkRib" },
  bronchus: { orientation: "h", index: 118, labelKey: "landmarkBronchus" },
  vessel: { orientation: "h", index: 136, labelKey: "landmarkVessel" },
  ggo: { orientation: "v", index: 92, labelKey: "landmarkGgo" },
};

/**
 * Build a synthetic 256x256 axial chest CT slice in Hounsfield Units (HU).
 * Uses deterministic analytical geometry with mild anti-aliasing (~0.65 px transition)
 * to model continuous patient anatomy sampled on a reconstruction grid.
 */
export function generateChestPhantom(size = PHANTOM_SIZE) {
  const img = new Float64Array(size * size);
  const scale = size / 256;
  const cx = size / 2;
  const cy = size / 2 + 2 * scale;

  // Deterministic rib positions around elliptical thorax perimeter
  const ribs = [];
  const ribAngles = [-2.55, -2.08, -1.55, -1.02, -0.56, 0.54, 1.02, 1.52, 2.02, 2.52];
  for (const ang of ribAngles) {
    const rx = 95 * scale;
    const ry = 70 * scale;
    const px = cx + rx * Math.cos(ang);
    const py = cy + ry * Math.sin(ang);
    ribs.push({
      x: px,
      y: py,
      a: 5.8 * scale,
      b: 3.6 * scale,
      // Align rib long axis tangent to ellipse (rx cos θ, ry sin θ)
      rot: Math.atan2(ry * Math.cos(ang), -rx * Math.sin(ang)),
    });
  }

  // Right lung (viewer's left) and left lung (viewer's right) pulmonary vessels
  const vessels = [
    // Right lung (x < cx)
    { x: cx - 50 * scale, y: cy - 16 * scale, rx: 3.6 * scale, ry: 3.2 * scale, rot: 0.3, hu: 48 },
    { x: cx - 64 * scale, y: cy + 4 * scale, rx: 2.5 * scale, ry: 2.4 * scale, rot: 0.0, hu: 44 },
    { x: cx - 42 * scale, y: cy + 16 * scale, rx: 4.5 * scale, ry: 3.0 * scale, rot: -0.5, hu: 52 },
    { x: cx - 62 * scale, y: cy + 28 * scale, rx: 2.2 * scale, ry: 2.2 * scale, rot: 0.0, hu: 42 },
    { x: cx - 75 * scale, y: cy - 6 * scale, rx: 1.8 * scale, ry: 1.8 * scale, rot: 0.0, hu: 38 },
    { x: cx - 34 * scale, y: cy - 30 * scale, rx: 2.8 * scale, ry: 2.5 * scale, rot: 0.2, hu: 46 },
    // Left lung (x > cx)
    { x: cx + 48 * scale, y: cy - 20 * scale, rx: 3.4 * scale, ry: 2.9 * scale, rot: -0.3, hu: 48 },
    { x: cx + 66 * scale, y: cy + 6 * scale, rx: 4.8 * scale, ry: 3.2 * scale, rot: 0.4, hu: 54 },
    { x: cx + 48 * scale, y: cy + 24 * scale, rx: 3.8 * scale, ry: 2.6 * scale, rot: -0.2, hu: 50 },
    { x: cx + 74 * scale, y: cy - 10 * scale, rx: 2.0 * scale, ry: 2.0 * scale, rot: 0.0, hu: 40 },
    { x: cx + 78 * scale, y: cy + 22 * scale, rx: 1.7 * scale, ry: 1.7 * scale, rot: 0.0, hu: 38 },
    { x: cx + 38 * scale, y: cy - 4 * scale, rx: 2.7 * scale, ry: 2.7 * scale, rot: 0.0, hu: 46 },
  ];

  // Bronchial ring positioned in left lung (viewer's right), right lung has a smaller bronchus
  const bronchi = [
    { x: cx + 52 * scale, y: cy - 12 * scale, rOut: 6.2 * scale, rIn: 3.8 * scale, huWall: 22, huLumen: -990 },
    { x: cx - 44 * scale, y: cy - 8 * scale, rOut: 4.0 * scale, rIn: 2.3 * scale, huWall: 18, huLumen: -988 },
  ];

  // Ground-glass opacity (GGO) patch in right lung (viewer's left)
  const ggo = { x: cx - 36 * scale, y: cy + 20 * scale, rx: 16 * scale, ry: 12 * scale };

  // Subtle deterministic parenchyma texture (very low amplitude organic variation)
  const rand = mulberry32(20220769);
  const parenGradPhaseX = 0.065 / scale;
  const parenGradPhaseY = 0.055 / scale;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      // Base: air inside CT field of view
      let hu = -1000;

      // Outer thorax skin/fat contour
      const bodyDist = ellipseSDF(x, y, cx, cy, 106 * scale, 80 * scale);
      const bodyMask = smoothCoverage(bodyDist, 0.7 * scale);
      if (bodyMask > 0) {
        hu = lerp(hu, -95, bodyMask); // Subcutaneous fat rim

        // Inner muscle / chest wall
        const muscleDist = ellipseSDF(x, y, cx, cy, 98 * scale, 72 * scale);
        const muscleMask = smoothCoverage(muscleDist, 0.75 * scale);
        hu = lerp(hu, 48, muscleMask);

        // Soft-tissue inner cavity base (slightly darker fat/mediastinal background)
        const innerDist = ellipseSDF(x, y, cx, cy, 88 * scale, 62 * scale);
        const innerMask = smoothCoverage(innerDist, 0.8 * scale);
        hu = lerp(hu, -65, innerMask);

        // Right lung (viewer's left) — composite of two overlapping ellipses
        const rLungA = ellipseSDF(x, y, cx - 48 * scale, cy + 2 * scale, 35 * scale, 48 * scale, 0.14);
        const rLungB = ellipseSDF(x, y, cx - 40 * scale, cy - 12 * scale, 25 * scale, 32 * scale, -0.22);
        const rLungDist = Math.min(rLungA, rLungB);
        const rLungMask = smoothCoverage(rLungDist, 0.75 * scale);

        // Left lung (viewer's right) — slightly narrower anteriorly for heart
        const lLungA = ellipseSDF(x, y, cx + 51 * scale, cy + 5 * scale, 33 * scale, 45 * scale, -0.15);
        const lLungB = ellipseSDF(x, y, cx + 44 * scale, cy - 14 * scale, 23 * scale, 28 * scale, 0.2);
        const lLungDist = Math.min(lLungA, lLungB);
        const lLungMask = smoothCoverage(lLungDist, 0.75 * scale);

        const lungMask = Math.max(rLungMask, lLungMask);
        if (lungMask > 0) {
          // Subtle gravity-dependent attenuation gradient (posterior slightly denser)
          const grav = 22 * ((y - cy) / (50 * scale));
          const wave = 8 * Math.sin(x * parenGradPhaseX + 0.5) * Math.cos(y * parenGradPhaseY - 0.3);
          const tiny = (rand() - 0.5) * 4;
          const parenHU = -855 + grav + wave + tiny;
          hu = lerp(hu, parenHU, lungMask);

          // Thin oblique fissure curve in right lung
          if (rLungMask > 0.5) {
            const fy = cy + 3 * scale + 0.34 * (x - (cx - 48 * scale)) + 4 * Math.sin((x - cx) * 0.09);
            const fDist = Math.abs(y - fy);
            if (fDist < 1.3 * scale) {
              const fMask = smoothCoverage(fDist - 0.45 * scale, 0.55 * scale);
              hu = lerp(hu, -685, fMask * rLungMask);
            }
          }

          // Subtle feathered ground-glass opacity (GGO) patch
          if (rLungMask > 0.1) {
            const gx = (x - ggo.x) / ggo.rx;
            const gy = (y - ggo.y) / ggo.ry;
            const gr2 = gx * gx + gy * gy;
            if (gr2 < 2.2) {
              const gWeight = Math.exp(-1.55 * gr2) * rLungMask;
              hu = lerp(hu, -575, gWeight * 0.85);
            }
          }
        }

        // Mediastinum / cardiac silhouette
        const heartDist = ellipseSDF(x, y, cx + 10 * scale, cy - 10 * scale, 26 * scale, 30 * scale, -0.35);
        const heartMask = smoothCoverage(heartDist, 0.75 * scale);
        hu = lerp(hu, 40, heartMask);

        // Ascending & descending aorta / pulmonary trunk
        const ascAorta = smoothCoverage(ellipseSDF(x, y, cx - 2 * scale, cy - 20 * scale, 9.5 * scale, 9.5 * scale), 0.55 * scale);
        const descAorta = smoothCoverage(ellipseSDF(x, y, cx + 10 * scale, cy + 28 * scale, 9.0 * scale, 9.0 * scale), 0.55 * scale);
        const trachea = smoothCoverage(ellipseSDF(x, y, cx - 1 * scale, cy + 8 * scale, 6.2 * scale, 5.2 * scale), 0.5 * scale);
        const tracheaLumen = smoothCoverage(ellipseSDF(x, y, cx - 1 * scale, cy + 8 * scale, 4.4 * scale, 3.6 * scale), 0.45 * scale);

        hu = lerp(hu, 52, ascAorta);
        hu = lerp(hu, 54, descAorta);
        hu = lerp(hu, 24, trachea);
        hu = lerp(hu, -992, tracheaLumen);

        // Small fat pad around pericardium
        const fatPad = smoothCoverage(ellipseSDF(x, y, cx - 10 * scale, cy - 28 * scale, 9 * scale, 5.5 * scale, 0.4), 0.65 * scale);
        hu = lerp(hu, -85, fatPad * 0.7);

        // Pulmonary vessels inside lung fields
        for (const v of vessels) {
          const d = ellipseSDF(x, y, v.x, v.y, v.rx, v.ry, v.rot);
          if (d < 1.5 * scale) {
            hu = lerp(hu, v.hu, smoothCoverage(d, 0.5 * scale));
          }
        }

        // Bronchial wall rings
        for (const br of bronchi) {
          const dOut = Math.hypot(x - br.x, y - br.y) - br.rOut;
          if (dOut < 1.5 * scale) {
            const wallMask = smoothCoverage(dOut, 0.45 * scale);
            hu = lerp(hu, br.huWall, wallMask);
            const dIn = Math.hypot(x - br.x, y - br.y) - br.rIn;
            if (dIn < 1.5 * scale) {
              const lumMask = smoothCoverage(dIn, 0.45 * scale);
              hu = lerp(hu, br.huLumen, lumMask);
            }
          }
        }

        // Sternum (anterior high-contrast bone)
        const sternDist = ellipseSDF(x, y, cx, cy - 64 * scale, 13 * scale, 4.8 * scale);
        const sternCortex = smoothCoverage(sternDist, 0.5 * scale);
        const sternMarrow = smoothCoverage(ellipseSDF(x, y, cx, cy - 64 * scale, 9.5 * scale, 2.4 * scale), 0.5 * scale);
        hu = lerp(hu, 840, sternCortex);
        hu = lerp(hu, 210, sternMarrow);

        // Spine / vertebral body (posterior high-contrast bone)
        const spineDist = ellipseSDF(x, y, cx, cy + 49 * scale, 15 * scale, 13 * scale);
        const spineCortex = smoothCoverage(spineDist, 0.5 * scale);
        const spineMarrow = smoothCoverage(ellipseSDF(x, y, cx, cy + 49 * scale, 11 * scale, 9 * scale), 0.5 * scale);
        const canal = smoothCoverage(ellipseSDF(x, y, cx, cy + 60 * scale, 6.2 * scale, 5.0 * scale), 0.45 * scale);
        const spinous = smoothCoverage(ellipseSDF(x, y, cx, cy + 68 * scale, 3.8 * scale, 7.2 * scale), 0.45 * scale);

        hu = lerp(hu, 960, spinous);
        hu = lerp(hu, 980, spineCortex);
        hu = lerp(hu, 240, spineMarrow);
        hu = lerp(hu, 25, canal);

        // Ribs (sharp cortical bone rings ideal for visualizing kernel overshoot/ringing)
        for (const rib of ribs) {
          const rd = ellipseSDF(x, y, rib.x, rib.y, rib.a, rib.b, rib.rot);
          if (rd < 1.5 * scale) {
            const cortex = smoothCoverage(rd, 0.45 * scale);
            hu = lerp(hu, 1020, cortex);
            const md = ellipseSDF(x, y, rib.x, rib.y, rib.a * 0.56, rib.b * 0.52, rib.rot);
            if (md < 1.5 * scale) {
              hu = lerp(hu, 260, smoothCoverage(md, 0.45 * scale));
            }
          }
        }
      }

      img[y * size + x] = hu;
    }
  }

  return img;
}

/**
 * Generate a deterministic unit-variance Gaussian white-noise field and its 2D FFT.
 */
export function generateNoiseSpectrum(size = PHANTOM_SIZE, seed = 133742) {
  const n = size * size;
  const rand = mulberry32(seed);
  const white = new Float64Array(n);
  for (let i = 0; i < n; i += 2) {
    const u1 = Math.max(1e-12, rand());
    const u2 = rand();
    const mag = Math.sqrt(-2 * Math.log(u1));
    const ang = 2 * Math.PI * u2;
    white[i] = mag * Math.cos(ang);
    if (i + 1 < n) {
      white[i + 1] = mag * Math.sin(ang);
    }
  }
  return rfft2d(white, size, size);
}

/**
 * Precomputed simulation cache for fast interactive slider updates.
 */
export class CTKernelSimulator {
  constructor(size = PHANTOM_SIZE) {
    this.size = size;
    this.n = size * size;
    this.radialGrid = buildRadialFreqGrid(size, size);
    this.phantom = generateChestPhantom(size);
    this.airBaseline = -1000.0;

    // Precompute FFT of zero-air-referenced phantom
    const shifted = new Float64Array(this.n);
    for (let i = 0; i < this.n; i++) shifted[i] = this.phantom[i] - this.airBaseline;
    this.phantomSpec = rfft2d(shifted, size, size);

    // Precompute unit white-noise FFT spectrum (deterministic seed)
    this.noiseSpec = generateNoiseSpectrum(size, 20220769);

    // Precompute FBP ramp-noise weight sqrt(r / 0.25) so noise PSD ~ r * |H(r)|^2
    this.rampWeight = new Float64Array(this.n);
    for (let i = 0; i < this.n; i++) {
      const r = this.radialGrid[i];
      // Zero at DC to keep mean HU unbiased
      this.rampWeight[i] = r > 0 ? Math.sqrt(Math.min(r / 0.25, 2.2)) : 0;
    }

    // Calibrate noise scale so noiseLevel=1.0 yields ~35 HU RMS under default sharp kernel (gain=1.15)
    this.noiseScaleRef = this._computeSharpNoiseUnitRMS(1.15);
  }

  _computeSharpNoiseUnitRMS(refGain) {
    const tmpRe = new Float64Array(this.n);
    const tmpIm = new Float64Array(this.n);
    for (let i = 0; i < this.n; i++) {
      const w = this.rampWeight[i] * sharpKernelMTF(this.radialGrid[i], refGain);
      tmpRe[i] = this.noiseSpec.re[i] * w;
      tmpIm[i] = this.noiseSpec.im[i] * w;
    }
    const noise = irfft2d(tmpRe, tmpIm, this.size, this.size);
    let ss = 0;
    for (let i = 0; i < this.n; i++) ss += noise[i] * noise[i];
    return Math.sqrt(ss / this.n) || 1;
  }

  /**
   * Simulate sharp-kernel, ideal soft-kernel, and Wiener frequency-matched conversion
   * on the deterministic synthetic chest phantom.
   */
  simulate({ sharpGain = 1.15, noiseHU = 35, sigmaSoft = 0.20, wienerLambda = 0.08 }) {
    const { size, n, radialGrid, phantomSpec, noiseSpec, rampWeight, airBaseline } = this;
    const noiseAmp = noiseHU / this.noiseScaleRef;

    const sharpRe = new Float64Array(n);
    const sharpIm = new Float64Array(n);
    const softRe = new Float64Array(n);
    const softIm = new Float64Array(n);
    const softCleanRe = new Float64Array(n);
    const softCleanIm = new Float64Array(n);
    const wienerRe = new Float64Array(n);
    const wienerIm = new Float64Array(n);

    for (let i = 0; i < n; i++) {
      const r = radialGrid[i];
      const hSharp = sharpKernelMTF(r, sharpGain);
      const hSoft = softKernelMTF(r, sigmaSoft);
      const wMatch = wienerMatchFilter(r, sharpGain, sigmaSoft, wienerLambda);

      const nScale = noiseAmp * rampWeight[i];
      const pRe = phantomSpec.re[i];
      const pIm = phantomSpec.im[i];
      const nwRe = noiseSpec.re[i] * nScale;
      const nwIm = noiseSpec.im[i] * nScale;

      // Sharp = H_sharp * Phantom + H_sharp * RampNoise
      const sRe = hSharp * (pRe + nwRe);
      const sIm = hSharp * (pIm + nwIm);
      sharpRe[i] = sRe;
      sharpIm[i] = sIm;

      // Same-projection soft-kernel reference (shares noise realization with sharp)
      softRe[i] = hSoft * (pRe + nwRe);
      softIm[i] = hSoft * (pIm + nwIm);

      // Noise-free soft-kernel target H_soft * Phantom (illustrates bias-variance trade-off of λ)
      softCleanRe[i] = hSoft * pRe;
      softCleanIm[i] = hSoft * pIm;

      // Known-kernel Wiener / frequency-matched conversion applied to observed sharp image
      wienerRe[i] = wMatch * sRe;
      wienerIm[i] = wMatch * sIm;
    }

    const sharp = irfft2d(sharpRe, sharpIm, size, size);
    const softRef = irfft2d(softRe, softIm, size, size);
    const softClean = irfft2d(softCleanRe, softCleanIm, size, size);
    const converted = irfft2d(wienerRe, wienerIm, size, size);

    for (let i = 0; i < n; i++) {
      sharp[i] += airBaseline;
      softRef[i] += airBaseline;
      softClean[i] += airBaseline;
      converted[i] += airBaseline;
    }

    return {
      size,
      phantom: this.phantom,
      sharp,
      softRef,
      softClean,
      converted,
    };
  }

  /**
   * Apply known-kernel frequency-domain conversion to an arbitrary user-loaded 2D slice (size x size).
   * Preserves DC baseline and never uploads data anywhere.
   */
  filterExternalSlice(inputSlice, { sharpGain = 1.15, sigmaSoft = 0.20, wienerLambda = 0.08, mode = "wiener" }) {
    const { size, n, radialGrid } = this;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += inputSlice[i];
    mean /= n;

    const shifted = new Float64Array(n);
    for (let i = 0; i < n; i++) shifted[i] = inputSlice[i] - mean;

    const spec = rfft2d(shifted, size, size);
    const outRe = new Float64Array(n);
    const outIm = new Float64Array(n);
    const softRe = new Float64Array(n);
    const softIm = new Float64Array(n);

    for (let i = 0; i < n; i++) {
      const r = radialGrid[i];
      const w = mode === "wiener" ? wienerMatchFilter(r, sharpGain, sigmaSoft, wienerLambda) : softKernelMTF(r, sigmaSoft);
      const hs = softKernelMTF(r, sigmaSoft);
      outRe[i] = spec.re[i] * w;
      outIm[i] = spec.im[i] * w;
      softRe[i] = spec.re[i] * hs;
      softIm[i] = spec.im[i] * hs;
    }

    const converted = irfft2d(outRe, outIm, size, size);
    const softRef = irfft2d(softRe, softIm, size, size);
    for (let i = 0; i < n; i++) {
      converted[i] += mean;
      softRef[i] += mean;
    }

    return {
      size,
      phantom: null,
      sharp: inputSlice,
      softRef,
      softClean: null,
      converted,
    };
  }
}

/**
 * Exact mirror of ct_kernel_conversion/fusion.py:weight_img_two().
 * Returns { wFull, wPartial } for an intensity value in HU.
 */
export function fusionWeightsHU(hu, lower = -200.0, upper = 200.0, transitionMargin = 30.0) {
  const wl = 1.0 - (0.5 / transitionMargin) * (hu - (lower - transitionMargin));
  const wr = (0.5 / transitionMargin) * (hu - (upper - transitionMargin));
  const wFull = Math.max(0.0, Math.min(1.0, Math.max(wl, wr)));
  return { wFull, wPartial: 1.0 - wFull };
}

/**
 * Quantitative HU agreement metrics matching ct_kernel_conversion/dicom_io.py:compute_metrics().
 */
export function computeMetrics(pred, ref, clipMin = -1100, clipMax = 1500) {
  const n = pred.length;
  let sumAbs = 0;
  let sumSq = 0;
  let midAbs = 0;
  let midCount = 0;
  let maxDiff = 0;

  for (let i = 0; i < n; i++) {
    const p = Math.max(clipMin, Math.min(clipMax, pred[i]));
    const r = Math.max(clipMin, Math.min(clipMax, ref[i]));
    const d = p - r;
    const ad = Math.abs(d);
    sumAbs += ad;
    sumSq += d * d;
    if (ad > maxDiff) maxDiff = ad;
    if (r > -200 && r < 200) {
      midAbs += ad;
      midCount++;
    }
  }

  return {
    maeAll: sumAbs / n,
    rmseAll: Math.sqrt(sumSq / n),
    maeMid: midCount > 0 ? midAbs / midCount : Number.NaN,
    maxAbs: maxDiff,
  };
}
