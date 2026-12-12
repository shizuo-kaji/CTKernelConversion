"""High-level batch inference and DICOM conversion pipeline."""

from __future__ import annotations

from contextlib import nullcontext
import time
from pathlib import Path
from typing import Any

import numpy as np
import pydicom.uid
import torch

from .dicom_io import compute_metrics, discover_dicoms, read_dicom_hu, save_comparison_plots, write_dicom_hu
from .fusion import fuse_full_and_partial
from .model import CTKernelNet, load_model

DEFAULT_CLIPS: dict[str, tuple[float, float]] = {
    "full": (-2048.0, 4000.0),
    "partial": (-300.0, 300.0),
}


def default_weights_dir() -> Path:
    """Return the default ``weights/`` directory next to the package."""
    return Path(__file__).resolve().parent.parent / "weights"


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve ``auto`` to CUDA -> MPS -> CPU, or validate an explicit device string."""
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


class KernelConverter:
    """Convert sharp-kernel CT slices or DICOM trees to soft-kernel equivalents."""

    def __init__(
        self,
        weights_dir: str | Path | None = None,
        mode: str = "fused",
        device: str = "auto",
        lower: float = -200.0,
        upper: float = 200.0,
        transition_margin: float = 30.0,
        clip: tuple[float, float] = (-1100.0, 1500.0),
        preserve_fov_value: float | None = -2048.0,
    ) -> None:
        if mode not in ("fused", "full", "partial"):
            raise ValueError(f"Unsupported mode '{mode}'. Choose from 'fused', 'full', 'partial'.")

        self.weights_dir = Path(weights_dir) if weights_dir is not None else default_weights_dir()
        self.mode = mode
        self.device = resolve_device(device)
        self.lower = lower
        self.upper = upper
        self.transition_margin = transition_margin
        self.clip = clip
        self.preserve_fov_value = preserve_fov_value

        self.models: dict[str, CTKernelNet] = {}
        variants = ("full", "partial") if mode == "fused" else (mode,)
        for variant in variants:
            self.models[variant] = load_model(self.weights_dir, variant=variant, device=self.device)

    @torch.inference_mode()
    def predict_batch(self, hu_batch: np.ndarray, variant: str) -> np.ndarray:
        """Run one model variant on a batch ``(B, H, W)`` of HU slices."""
        if variant not in self.models:
            raise ValueError(f"Model '{variant}' is not loaded in mode='{self.mode}'.")
        c_min, c_max = DEFAULT_CLIPS[variant]
        clipped = np.clip(hu_batch.astype(np.float32), c_min, c_max)
        normed = 2.0 * (clipped - c_min) / (c_max - c_min) - 1.0
        tensor = torch.from_numpy(normed[:, np.newaxis, :, :]).to(self.device)
        ctx = (
            torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=torch.backends.cudnn.benchmark,
                deterministic=torch.backends.cudnn.deterministic,
                allow_tf32=False,
            )
            if self.device.type == "cuda"
            else nullcontext()
        )
        with ctx:
            out = self.models[variant](tensor).cpu().numpy()[:, 0, :, :]
        return (0.5 * (out + 1.0) * (c_max - c_min) + c_min).astype(np.float32)

    def convert_slice(self, hu: np.ndarray) -> np.ndarray:
        """Convert a single 2D HU numpy array according to ``self.mode``."""
        if hu.ndim != 2:
            raise ValueError(f"Expected a 2D slice, got shape {hu.shape}")
        batch = hu[np.newaxis, :, :]
        if self.mode == "fused":
            full_hu = self.predict_batch(batch, "full")[0]
            partial_hu = self.predict_batch(batch, "partial")[0]
            return fuse_full_and_partial(
                full_hu,
                partial_hu,
                orig_hu=hu,
                lower=self.lower,
                upper=self.upper,
                transition_margin=self.transition_margin,
                clip=self.clip,
                preserve_fov_value=self.preserve_fov_value,
            )
        pred = self.predict_batch(batch, self.mode)[0]
        if self.preserve_fov_value is not None:
            pred = np.where(hu == self.preserve_fov_value, np.float32(self.preserve_fov_value), pred)
        return pred.astype(np.float32)

    def convert_directory(
        self,
        input_path: str | Path,
        output_dir: str | Path,
        batch_size: int = 4,
        update_uid: bool = False,
        save_intermediate: bool = False,
        truth_dir: str | Path | None = None,
        plot: bool = False,
    ) -> dict[str, Any]:
        """Convert all DICOM slices under ``input_path`` and write results to ``output_dir``."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        dicoms = discover_dicoms(input_path)
        if not dicoms:
            raise FileNotFoundError(f"No .dcm/.DCM files found under '{input_path}'.")

        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        truth_root = Path(truth_dir) if truth_dir is not None else None
        if plot and truth_root is None:
            raise ValueError("--plot requires --truth to compare against ground truth slices.")

        series_uids: dict[Path, str] = {}
        t0 = time.perf_counter()
        slice_metrics: list[dict[str, Any]] = []
        sharp_metrics: list[dict[str, float]] = []

        for start in range(0, len(dicoms), batch_size):
            chunk = dicoms[start : start + batch_size]
            loaded = [read_dicom_hu(abs_p) for abs_p, _ in chunk]
            datasets = [item[0] for item in loaded]
            orig_list = [item[1] for item in loaded]

            # Group only matching shapes into a single tensor batch; fall back safely if mixed shapes occur.
            shapes = {arr.shape for arr in orig_list}
            if len(shapes) == 1:
                orig_batch = np.stack(orig_list, axis=0)
                full_batch = self.predict_batch(orig_batch, "full") if "full" in self.models else None
                part_batch = self.predict_batch(orig_batch, "partial") if "partial" in self.models else None
            else:
                full_batch = (
                    [self.predict_batch(arr[np.newaxis], "full")[0] for arr in orig_list]
                    if "full" in self.models else None
                )
                part_batch = (
                    [self.predict_batch(arr[np.newaxis], "partial")[0] for arr in orig_list]
                    if "partial" in self.models else None
                )

            for idx, (abs_p, rel_p) in enumerate(chunk):
                orig_hu = orig_list[idx]
                ds = datasets[idx]
                full_hu = full_batch[idx] if full_batch is not None else None
                part_hu = part_batch[idx] if part_batch is not None else None

                if self.mode == "fused":
                    assert full_hu is not None and part_hu is not None
                    out_hu = fuse_full_and_partial(
                        full_hu,
                        part_hu,
                        orig_hu=orig_hu,
                        lower=self.lower,
                        upper=self.upper,
                        transition_margin=self.transition_margin,
                        clip=self.clip,
                        preserve_fov_value=self.preserve_fov_value,
                    )
                elif self.mode == "full":
                    assert full_hu is not None
                    out_hu = (
                        np.where(orig_hu == self.preserve_fov_value, np.float32(self.preserve_fov_value), full_hu)
                        if self.preserve_fov_value is not None else full_hu
                    )
                else:
                    assert part_hu is not None
                    out_hu = part_hu

                series_uid: str | None = None
                sop_uid: str | None = None
                if update_uid:
                    parent = rel_p.parent
                    if parent not in series_uids:
                        series_uids[parent] = pydicom.uid.generate_uid()
                    series_uid = series_uids[parent]
                    sop_uid = pydicom.uid.generate_uid()

                write_dicom_hu(ds, out_hu, out_root / rel_p, series_uid=series_uid, sop_uid=sop_uid)

                if save_intermediate and self.mode == "fused":
                    assert full_hu is not None and part_hu is not None
                    write_dicom_hu(ds, full_hu, out_root / "_intermediate" / "full" / rel_p, series_uid=series_uid, sop_uid=sop_uid)
                    write_dicom_hu(ds, part_hu, out_root / "_intermediate" / "partial" / rel_p, series_uid=series_uid, sop_uid=sop_uid)

                if truth_root is not None:
                    truth_path = truth_root / rel_p
                    if not truth_path.is_file():
                        raise FileNotFoundError(f"Matching ground truth DICOM not found: {truth_path}")
                    _, truth_hu = read_dicom_hu(truth_path)
                    m_conv = compute_metrics(out_hu, truth_hu, orig_hu=orig_hu, clip=self.clip)
                    m_sharp = compute_metrics(orig_hu, truth_hu, orig_hu=orig_hu, clip=self.clip)
                    slice_metrics.append({"file": str(rel_p), **m_conv})
                    sharp_metrics.append(m_sharp)

                    if plot:
                        save_comparison_plots(
                            out_root / "_plots",
                            str(rel_p.with_suffix("")),
                            out_hu,
                            truth_hu,
                            orig_hu,
                            full_hu=full_hu if self.mode == "fused" else None,
                            clip=self.clip,
                        )

        elapsed = time.perf_counter() - t0
        summary: dict[str, Any] = {
            "num_slices": len(dicoms),
            "elapsed_sec": elapsed,
            "device": str(self.device),
            "mode": self.mode,
            "output_dir": str(out_root),
            "slices": slice_metrics,
        }

        if slice_metrics:
            keys = [k for k in slice_metrics[0] if k != "file"]
            summary["mean_metrics"] = {
                k: float(np.mean([m[k] for m in slice_metrics if k in m])) for k in keys
            }
            summary["baseline_sharp_metrics"] = {
                k: float(np.mean([m[k] for m in sharp_metrics if k in m])) for k in keys
            }

        return summary
