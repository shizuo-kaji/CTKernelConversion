"""DICOM I/O, natural path discovery, metrics, and optional evaluation plotting."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian


def _natural_sort_key(path: Path) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(path))]


def discover_dicoms(input_path: str | Path) -> list[tuple[Path, Path]]:
    """Discover DICOM files under ``input_path`` as ``(abs_path, rel_path)`` pairs."""
    root = Path(input_path)
    if not root.exists():
        raise FileNotFoundError(f"Input path does not exist: {root}")

    if root.is_file():
        return [(root, Path(root.name))]

    files = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() == ".dcm"
    ]
    files.sort(key=_natural_sort_key)
    return [(p, p.relative_to(root)) for p in files]


def read_dicom_hu(path: str | Path) -> tuple[Dataset, np.ndarray]:
    """Read a DICOM slice and convert pixel values to Hounsfield Units (float32)."""
    ds = pydicom.dcmread(str(path), force=True)
    if not hasattr(ds, "file_meta") or not getattr(ds.file_meta, "TransferSyntaxUID", None):
        ds.ensure_file_meta()
        ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    hu = ds.pixel_array.astype(np.float32) * slope + intercept
    return ds, hu


def write_dicom_hu(
    ds: Dataset,
    hu: np.ndarray,
    out_path: str | Path,
    series_uid: str | None = None,
    sop_uid: str | None = None,
) -> None:
    """Write a float32 HU slice into a DICOM dataset preserving original rescale & dtype."""
    out_ds = ds.copy()
    orig_dtype = out_ds.pixel_array.dtype
    slope = float(getattr(out_ds, "RescaleSlope", 1.0))
    intercept = float(getattr(out_ds, "RescaleIntercept", 0.0))

    raw = np.round((hu.astype(np.float32) - intercept) / slope)
    if np.issubdtype(orig_dtype, np.integer):
        info = np.iinfo(orig_dtype)
        raw = np.clip(raw, info.min, info.max)
    stored = raw.astype(orig_dtype)

    out_ds.PixelData = stored.tobytes()
    if hasattr(out_ds, "file_meta") and getattr(out_ds.file_meta, "TransferSyntaxUID", None):
        if out_ds.file_meta.TransferSyntaxUID.is_compressed:
            out_ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    if series_uid is not None:
        out_ds.SeriesInstanceUID = series_uid
    if sop_uid is not None:
        out_ds.SOPInstanceUID = sop_uid
        if hasattr(out_ds, "file_meta") and "MediaStorageSOPInstanceUID" in out_ds.file_meta:
            out_ds.file_meta.MediaStorageSOPInstanceUID = sop_uid

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out_ds.save_as(str(dest))


def compute_metrics(
    pred_hu: np.ndarray,
    truth_hu: np.ndarray,
    orig_hu: np.ndarray | None = None,
    clip: tuple[float, float] = (-1100.0, 1500.0),
    body_threshold: float = -990.0,
) -> dict[str, float]:
    """Compute quantitative HU agreement metrics between prediction and ground truth."""
    c_min, c_max = clip
    pred_c = np.clip(pred_hu.astype(np.float32), c_min, c_max)
    truth_c = np.clip(truth_hu.astype(np.float32), c_min, c_max)
    err = pred_c - truth_c

    metrics: dict[str, float] = {
        "mae_all": float(np.abs(err).mean()),
        "rmse_all": float(np.sqrt(np.mean(err ** 2))),
    }

    if orig_hu is not None:
        body_mask = orig_hu > body_threshold
        if np.any(body_mask):
            body_err = err[body_mask]
            p5, p95 = np.percentile(np.abs(body_err), [5, 95])
            metrics["mae_body"] = float(np.abs(body_err).mean())
            metrics["median_body"] = float(np.median(body_err))
            metrics["abs_p5_body"] = float(p5)
            metrics["abs_p95_body"] = float(p95)

    mid_mask = (truth_c > -200.0) & (truth_c < 200.0)
    if np.any(mid_mask):
        metrics["mae_mid_hu"] = float(np.abs(err[mid_mask]).mean())

    return metrics


def save_comparison_plots(
    out_dir: str | Path,
    rel_stem: str,
    pred_hu: np.ndarray,
    truth_hu: np.ndarray,
    orig_hu: np.ndarray,
    full_hu: np.ndarray | None = None,
    clip: tuple[float, float] = (-1100.0, 1500.0),
) -> None:
    """Save error histogram, spatial difference map, and HU distribution plots."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for --plot. Install it via `pip install -e \".[plot]\"`."
        ) from exc

    c_min, c_max = clip
    pred_c = np.clip(pred_hu, c_min, c_max)
    truth_c = np.clip(truth_hu, c_min, c_max)
    body_mask = orig_hu > -990.0

    dest_dir = Path(out_dir) / Path(rel_stem).parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = Path(rel_stem).name

    # 1. Error histogram
    fig, ax = plt.subplots(figsize=(10, 6))
    diff_pred = (pred_c - truth_c)[body_mask]
    series = [diff_pred.ravel()]
    labels = ["converted"]
    if full_hu is not None:
        diff_full = (np.clip(full_hu, c_min, c_max) - truth_c)[body_mask]
        series.append(diff_full.ravel())
        labels.append("full_only")
    ax.hist(series, bins=100, range=(-100, 100), density=True, label=labels, alpha=0.75)
    ax.legend(loc="upper right")
    ax.set_title(f"{name}: body MAE = {np.abs(diff_pred).mean():.2f} HU")
    ax.set_xlabel("Prediction - Ground Truth (HU)")
    fig.tight_layout()
    fig.savefig(dest_dir / f"error_{name}.png", dpi=150)
    plt.close(fig)

    # 2. Difference heatmap
    ncols = 2 if full_hu is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 6), squeeze=False)
    im = axes[0, 0].imshow(pred_c - truth_c, cmap="coolwarm", vmin=-50, vmax=50)
    axes[0, 0].set_title("Converted - Ground Truth")
    if full_hu is not None:
        im = axes[0, 1].imshow(np.clip(full_hu, c_min, c_max) - truth_c, cmap="coolwarm", vmin=-50, vmax=50)
        axes[0, 1].set_title("Full Only - Ground Truth")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    fig.savefig(dest_dir / f"diff_{name}.png", dpi=150)
    plt.close(fig)

    # 3. HU histogram
    fig, ax = plt.subplots(figsize=(10, 6))
    hist_data = [pred_c.ravel(), truth_c.ravel()]
    hist_labels = ["converted", "ground_truth"]
    if full_hu is not None:
        hist_data.append(np.clip(full_hu, c_min, c_max).ravel())
        hist_labels.append("full_only")
    ax.hist(hist_data, range=(c_min, c_max), bins=60, label=hist_labels, alpha=0.6)
    ax.legend(loc="upper right")
    ax.set_xlabel("HU")
    fig.tight_layout()
    fig.savefig(dest_dir / f"hist_{name}.png", dpi=150)
    plt.close(fig)
