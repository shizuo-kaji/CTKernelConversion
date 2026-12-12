"""HU-range fusion between full-range and soft-tissue partial-range models."""

from __future__ import annotations

import numpy as np


def weight_img_two(
    im_partial: np.ndarray,
    lower: float = -200.0,
    upper: float = 200.0,
    transition_margin: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth fusion weights ``(w_full, w_partial)`` over ``[lower, upper]``.

    Returns ``w_full = 1`` outside ``[lower - margin, upper + margin]`` and
    ``w_partial = 1`` inside ``[lower + margin, upper - margin]``, with linear ramps
    across each transition band of width ``2 * transition_margin``.
    """
    if transition_margin <= 0:
        raise ValueError(f"transition_margin must be positive, got {transition_margin}")
    if lower >= upper:
        raise ValueError(f"lower ({lower}) must be strictly less than upper ({upper})")

    wl = 1.0 - (0.5 / transition_margin) * (im_partial - (lower - transition_margin))
    wr = (0.5 / transition_margin) * (im_partial - (upper - transition_margin))
    w_full = np.clip(np.maximum(wl, wr), 0.0, 1.0).astype(np.float32)
    return w_full, (1.0 - w_full).astype(np.float32)


def fuse_full_and_partial(
    full_hu: np.ndarray,
    partial_hu: np.ndarray,
    orig_hu: np.ndarray | None = None,
    lower: float = -200.0,
    upper: float = 200.0,
    transition_margin: float = 30.0,
    clip: tuple[float, float] = (-1100.0, 1500.0),
    preserve_fov_value: float | None = -2048.0,
) -> np.ndarray:
    """Fuse full-range and partial-range HU predictions."""
    c_min, c_max = clip
    full_clipped = np.clip(full_hu.astype(np.float32), c_min, c_max)
    partial_clipped = np.clip(partial_hu.astype(np.float32), c_min, c_max)

    w_full, w_partial = weight_img_two(
        partial_clipped,
        lower=lower,
        upper=upper,
        transition_margin=transition_margin,
    )
    fused = w_full * full_clipped + w_partial * partial_clipped

    if orig_hu is not None and preserve_fov_value is not None:
        fused = np.where(orig_hu == preserve_fov_value, np.float32(preserve_fov_value), fused)
    return fused.astype(np.float32)
