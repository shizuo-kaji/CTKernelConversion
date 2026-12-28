/**
 * Exact iterative radix-2 Cooley-Tukey 1D and 2D FFT/IFFT on Float64Array,
 * radial power spectrum averaging, and CT kernel MTF/filter utilities.
 */

const planCache = new Map();

function isPowerOfTwo(n) {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

function getPlan1D(n) {
  let plan = planCache.get(n);
  if (plan) return plan;
  if (!isPowerOfTwo(n)) {
    throw new RangeError(`FFT length must be a power of two, got ${n}`);
  }
  const bits = Math.round(Math.log2(n));
  const rev = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let y = 0;
    for (let b = 0; b < bits; b++) {
      y = (y << 1) | (x & 1);
      x >>= 1;
    }
    rev[i] = y;
  }

  // Precompute cos/sin tables for each butterfly stage
  const stages = [];
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const cos = new Float64Array(half);
    const sin = new Float64Array(half);
    const angleStep = (-2 * Math.PI) / len;
    for (let j = 0; j < half; j++) {
      const angle = angleStep * j;
      cos[j] = Math.cos(angle);
      sin[j] = Math.sin(angle);
    }
    stages.push({ len, half, cos, sin });
  }

  plan = { n, rev, stages };
  planCache.set(n, plan);
  return plan;
}

/**
 * In-place 1D complex FFT (inverse = false) or IFFT (inverse = true).
 * @param {Float64Array} re Real part (length n)
 * @param {Float64Array} im Imaginary part (length n)
 * @param {boolean} [inverse=false]
 */
export function fft1d(re, im, inverse = false) {
  const n = re.length;
  if (im.length !== n) {
    throw new RangeError("Real and imaginary arrays must have equal length");
  }
  const { rev, stages } = getPlan1D(n);

  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (j > i) {
      let tmp = re[i];
      re[i] = re[j];
      re[j] = tmp;
      tmp = im[i];
      im[i] = im[j];
      im[j] = tmp;
    }
  }

  const sign = inverse ? -1 : 1;
  for (let s = 0; s < stages.length; s++) {
    const { len, half, cos, sin } = stages[s];
    for (let start = 0; start < n; start += len) {
      for (let j = 0; j < half; j++) {
        const idx1 = start + j;
        const idx2 = idx1 + half;
        const wr = cos[j];
        const wi = sign * sin[j];
        const tr = wr * re[idx2] - wi * im[idx2];
        const ti = wr * im[idx2] + wi * re[idx2];
        re[idx2] = re[idx1] - tr;
        im[idx2] = im[idx1] - ti;
        re[idx1] += tr;
        im[idx1] += ti;
      }
    }
  }

  if (inverse) {
    const invN = 1 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

/**
 * In-place 2D complex FFT (inverse = false) or IFFT (inverse = true)
 * on row-major arrays of size width * height (both powers of two).
 */
export function fft2d(re, im, width, height, inverse = false) {
  if (!isPowerOfTwo(width) || !isPowerOfTwo(height)) {
    throw new RangeError(`2D FFT dimensions must be powers of two, got ${width}x${height}`);
  }
  if (re.length !== width * height || im.length !== width * height) {
    throw new RangeError("Array length does not match width * height");
  }

  const rowRe = new Float64Array(width);
  const rowIm = new Float64Array(width);
  for (let y = 0; y < height; y++) {
    const off = y * width;
    rowRe.set(re.subarray(off, off + width));
    rowIm.set(im.subarray(off, off + width));
    fft1d(rowRe, rowIm, inverse);
    re.set(rowRe, off);
    im.set(rowIm, off);
  }

  const colRe = new Float64Array(height);
  const colIm = new Float64Array(height);
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      const idx = y * width + x;
      colRe[y] = re[idx];
      colIm[y] = im[idx];
    }
    fft1d(colRe, colIm, inverse);
    for (let y = 0; y < height; y++) {
      const idx = y * width + x;
      re[idx] = colRe[y];
      im[idx] = colIm[y];
    }
  }
}

/**
 * Convenience: forward 2D FFT of a real Float64Array image.
 */
export function rfft2d(realImage, width, height) {
  const re = new Float64Array(realImage);
  const im = new Float64Array(width * height);
  fft2d(re, im, width, height, false);
  return { re, im };
}

/**
 * Convenience: inverse 2D FFT returning real part as Float64Array.
 */
export function irfft2d(specRe, specIm, width, height) {
  const re = new Float64Array(specRe);
  const im = new Float64Array(specIm);
  fft2d(re, im, width, height, true);
  return re;
}

/**
 * Spatial energy sum |x|^2.
 */
export function spatialEnergy(data) {
  let sum = 0;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    sum += v * v;
  }
  return sum;
}

/**
 * Frequency-domain Parseval energy: (1 / (W*H)) * sum |X(u,v)|^2.
 */
export function spectralEnergy(re, im) {
  const n = re.length;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    sum += re[i] * re[i] + im[i] * im[i];
  }
  return sum / n;
}

/**
 * Compute normalized radial frequency r in [0, sqrt(0.5)] (Nyquist along axes = 0.5 cycles/px)
 * for FFT bin index (kx, ky).
 */
export function radialFrequencyAtBin(kx, ky, width, height) {
  const ux = (kx <= width / 2 ? kx : kx - width) / width;
  const vy = (ky <= height / 2 ? ky : ky - height) / height;
  return Math.hypot(ux, vy);
}

/**
 * Precompute radial frequency grid for a W x H FFT (unshifted bin order).
 */
export function buildRadialFreqGrid(width, height) {
  const grid = new Float64Array(width * height);
  for (let y = 0; y < height; y++) {
    const vy = (y <= height / 2 ? y : y - height) / height;
    const off = y * width;
    for (let x = 0; x < width; x++) {
      const ux = (x <= width / 2 ? x : x - width) / width;
      grid[off + x] = Math.hypot(ux, vy);
    }
  }
  return grid;
}

/**
 * Compute azimuthally averaged 2D FFT power spectral density (PSD)
 * over [0, 0.5] cycles/pixel in `numBins` bins.
 * Subtracts the image mean by default so DC does not dominate the display.
 * Uses optional 2D Hann window to suppress boundary leakage for spectral inspection.
 */
export function radialPowerSpectrum(image, width, height, options = {}) {
  const { numBins = Math.floor(Math.min(width, height) / 2), subtractMean = true, hannWindow = false } = options;
  const n = width * height;
  const buf = new Float64Array(n);

  let mean = 0;
  if (subtractMean) {
    for (let i = 0; i < n; i++) mean += image[i];
    mean /= n;
  }

  let winEnergy = 0;
  if (hannWindow) {
    const wx = new Float64Array(width);
    const wy = new Float64Array(height);
    for (let x = 0; x < width; x++) {
      wx[x] = 0.5 * (1 - Math.cos((2 * Math.PI * x) / (width - 1)));
    }
    for (let y = 0; y < height; y++) {
      wy[y] = 0.5 * (1 - Math.cos((2 * Math.PI * y) / (height - 1)));
    }
    for (let y = 0; y < height; y++) {
      const off = y * width;
      const wye = wy[y];
      for (let x = 0; x < width; x++) {
        const w = wx[x] * wye;
        buf[off + x] = (image[off + x] - mean) * w;
        winEnergy += w * w;
      }
    }
  } else {
    for (let i = 0; i < n; i++) {
      buf[i] = image[i] - mean;
    }
    winEnergy = n;
  }

  const { re, im } = rfft2d(buf, width, height);
  const power = new Float64Array(numBins);
  const counts = new Float64Array(numBins);
  const freq = new Float64Array(numBins);
  const maxFreq = 0.5;

  for (let b = 0; b < numBins; b++) {
    freq[b] = ((b + 0.5) / numBins) * maxFreq;
  }

  const norm = winEnergy > 0 ? 1 / winEnergy : 1 / n;
  for (let y = 0; y < height; y++) {
    const vy = (y <= height / 2 ? y : y - height) / height;
    const off = y * width;
    for (let x = 0; x < width; x++) {
      const ux = (x <= width / 2 ? x : x - width) / width;
      const r = Math.hypot(ux, vy);
      if (r <= 0 || r > maxFreq) continue;
      let bin = Math.floor((r / maxFreq) * numBins);
      if (bin >= numBins) bin = numBins - 1;
      const idx = off + x;
      power[bin] += (re[idx] * re[idx] + im[idx] * im[idx]) * norm;
      counts[bin] += 1;
    }
  }

  for (let b = 0; b < numBins; b++) {
    if (counts[b] > 0) {
      power[b] /= counts[b];
    }
  }

  return { freq, power, counts };
}

/**
 * Soft-kernel low-pass MTF: Gaussian * mild Hann roll-off.
 * Returns 1 at DC (r = 0) and decays smoothly toward 0 at Nyquist (r = 0.5).
 * @param {number} r Radial frequency in cycles/pixel
 * @param {number} sigmaSoft Gaussian bandwidth parameter (cycles/pixel)
 */
export function softKernelMTF(r, sigmaSoft = 0.21) {
  const rn = Math.min(r / 0.5, 1.0);
  const gauss = Math.exp(-(r * r) / (2 * sigmaSoft * sigmaSoft));
  const hann = Math.pow(0.5 * (1 + Math.cos(Math.PI * rn)), 0.25);
  return gauss * hann;
}

/**
 * Sharp-kernel high-boost MTF: edge-enhancing ramp bump + high Nyquist roll-off.
 * Returns 1 at DC (r = 0), peaks above 1 in mid-high frequencies when gain > 0.
 * @param {number} r Radial frequency in cycles/pixel
 * @param {number} sharpGain Edge-enhancement gain (>= 0)
 */
export function sharpKernelMTF(r, sharpGain = 1.15) {
  const rn = Math.min(r / 0.5, Math.SQRT2);
  // Smooth band-pass peaking near r = 0.25 cycles/px (rn = 0.5)
  const u2 = 4 * rn * rn;
  const bump = u2 * Math.exp(1 - u2);
  const antiAlias = Math.exp(-(r * r) / (2 * 0.48 * 0.48));
  return Math.max(0.0, (1 + sharpGain * bump) * antiAlias);
}

/**
 * Known-kernel regularized Wiener / frequency-matched conversion filter W(r)
 * mapping a sharp-kernel spectrum to a target soft-kernel spectrum:
 *   W(r) = H_soft(r) * H_sharp(r) / (H_sharp(r)^2 + lambda(r))
 * where lambda(r) = 2 * lambda * (r / 0.5)^2 is a quadratic frequency weighting
 * that equals 0 at DC so mean HU is preserved.
 */
export function wienerMatchFilter(r, sharpGain, sigmaSoft, lambda = 0.08) {
  if (r === 0) return 1.0;
  const hSharp = sharpKernelMTF(r, sharpGain);
  const hSoft = softKernelMTF(r, sigmaSoft);
  const rn = Math.min(r / 0.5, Math.SQRT2);
  // Quadratic frequency weighting: zero at DC to preserve mean HU
  const nsr = lambda * 2.0 * rn * rn;
  return (hSoft * hSharp) / (hSharp * hSharp + nsr);
}

/**
 * Effective frequency-domain transfer function of the linear conversion applied
 * to the sharp image: H_eff(r) = H_sharp(r) * W(r).
 */
export function effectiveConvertedMTF(r, sharpGain, sigmaSoft, lambda = 0.08) {
  return sharpKernelMTF(r, sharpGain) * wienerMatchFilter(r, sharpGain, sigmaSoft, lambda);
}

/**
 * Apply a radially symmetric real filter function H(r) in the 2D FFT domain.
 */
export function applyRadialFilter(image, width, height, radialGrid, filterFn, dcBaseline = 0) {
  const n = width * height;
  const shifted = new Float64Array(n);
  if (dcBaseline !== 0) {
    for (let i = 0; i < n; i++) shifted[i] = image[i] - dcBaseline;
  } else {
    shifted.set(image);
  }
  const { re, im } = rfft2d(shifted, width, height);
  for (let i = 0; i < n; i++) {
    const h = filterFn(radialGrid[i]);
    re[i] *= h;
    im[i] *= h;
  }
  const out = irfft2d(re, im, width, height);
  if (dcBaseline !== 0) {
    for (let i = 0; i < n; i++) out[i] += dcBaseline;
  }
  return out;
}
