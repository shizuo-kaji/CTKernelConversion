"""Command-line interface for CTKernelConversion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .pipeline import KernelConverter

_ALLOWED_CONFIG_KEYS = {
    "input",
    "output",
    "mode",
    "weights_dir",
    "device",
    "batch_size",
    "lower",
    "upper",
    "transition_margin",
    "clip",
    "preserve_fov_value",
    "preserve_fov",
    "no_preserve_fov",
    "update_uid",
    "save_intermediate",
    "truth",
    "plot",
    "summary_json",
}

_DEFAULTS: dict[str, Any] = {
    "input": None,
    "output": None,
    "mode": "fused",
    "weights_dir": None,
    "device": "auto",
    "batch_size": 4,
    "lower": -200.0,
    "upper": 200.0,
    "transition_margin": 30.0,
    "clip": [-1100.0, 1500.0],
    "preserve_fov_value": -2048.0,
    "no_preserve_fov": False,
    "update_uid": False,
    "save_intermediate": False,
    "truth": None,
    "plot": False,
    "summary_json": None,
}


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a JSON configuration file for ``ct-kernel-convert``."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict):
        raise ValueError("JSON config must contain a top-level object.")

    unknown = sorted(set(raw.keys()) - _ALLOWED_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"Unknown key(s) in config JSON: {unknown}")

    cfg = dict(raw)
    if "preserve_fov" in cfg and "no_preserve_fov" not in cfg:
        cfg["no_preserve_fov"] = not bool(cfg.pop("preserve_fov"))
    else:
        cfg.pop("preserve_fov", None)
    return cfg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ct-kernel-convert",
        description="Convert sharp-kernel chest CT DICOM slices to soft-kernel equivalents using PyTorch.",
    )
    parser.add_argument("-c", "--config", default=None, help="Path to a JSON configuration file.")
    parser.add_argument("-i", "--input", default=None, help="Input DICOM file or directory (searched recursively)")
    parser.add_argument("-o", "--output", default=None, help="Output directory for converted DICOM files")
    parser.add_argument(
        "--mode",
        choices=["fused", "full", "partial"],
        default=None,
        help="Conversion mode: 'fused' combines full and partial models (default: fused)",
    )
    parser.add_argument("--weights-dir", default=None, help="Directory containing model weights (default: repo weights/)")
    parser.add_argument("--device", default=None, help="Torch device: auto, cpu, cuda, cuda:0, mps (default: auto)")
    parser.add_argument("-b", "--batch-size", type=int, default=None, help="Inference batch size (default: 4)")
    parser.add_argument("--lower", type=float, default=None, help="Lower HU bound of partial-model window (default: -200)")
    parser.add_argument("--upper", type=float, default=None, help="Upper HU bound of partial-model window (default: 200)")
    parser.add_argument(
        "--transition-margin",
        type=float,
        default=None,
        help="Half-width of linear fusion transition bands in HU (default: 30)",
    )
    parser.add_argument(
        "--clip",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN_HU", "MAX_HU"),
        help="Output HU clipping range for fused mode (default: -1100 1500)",
    )
    parser.add_argument(
        "--preserve-fov-value",
        type=float,
        default=None,
        help="Keep voxels equal to this HU value unchanged (default: -2048)",
    )
    parser.add_argument(
        "--no-preserve-fov",
        action="store_true",
        default=None,
        help="Disable outside-FOV HU preservation",
    )
    parser.add_argument(
        "--update-uid",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Assign fresh SeriesInstanceUID (per folder) and SOPInstanceUID (per slice) in output DICOMs",
    )
    parser.add_argument(
        "--save-intermediate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Also save full/ and partial/ intermediate DICOMs under <output>/_intermediate/",
    )
    parser.add_argument(
        "-t",
        "--truth",
        default=None,
        help="Optional reference soft-kernel DICOM directory for MAE/RMSE evaluation",
    )
    parser.add_argument(
        "-p",
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Save comparison plots under <output>/_plots/ (requires --truth and matplotlib)",
    )
    parser.add_argument(
        "--summary-json",
        default=None,
        help="Optional output path to save evaluation summary metrics as JSON",
    )
    return parser


def resolve_settings(args: argparse.Namespace) -> dict[str, Any]:
    """Merge defaults < JSON config < explicit CLI overrides."""
    merged = dict(_DEFAULTS)
    if args.config is not None:
        merged.update(load_config(args.config))

    for key in _DEFAULTS:
        cli_val = getattr(args, key, None)
        if cli_val is not None:
            merged[key] = cli_val
    return merged


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = resolve_settings(args)

    if not cfg["input"] or not cfg["output"]:
        parser.error("Both 'input' (-i/--input) and 'output' (-o/--output) must be provided via CLI or --config.")

    clip = cfg["clip"]
    converter = KernelConverter(
        weights_dir=cfg["weights_dir"],
        mode=cfg["mode"],
        device=cfg["device"],
        lower=float(cfg["lower"]),
        upper=float(cfg["upper"]),
        transition_margin=float(cfg["transition_margin"]),
        clip=(float(clip[0]), float(clip[1])),
        preserve_fov_value=None if cfg["no_preserve_fov"] else cfg["preserve_fov_value"],
    )
    summary = converter.convert_directory(
        input_path=cfg["input"],
        output_dir=cfg["output"],
        batch_size=int(cfg["batch_size"]),
        update_uid=bool(cfg["update_uid"]),
        save_intermediate=bool(cfg["save_intermediate"]),
        truth_dir=cfg["truth"],
        plot=bool(cfg["plot"]),
    )

    if cfg["summary_json"]:
        summary_path = Path(cfg["summary_json"])
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    print(
        f"Converted {summary['num_slices']} slice(s) in {summary['elapsed_sec']:.2f}s "
        f"[mode={summary['mode']}, device={summary['device']}] -> {summary['output_dir']}"
    )
    if "mean_metrics" in summary:
        base = summary["baseline_sharp_metrics"]
        conv = summary["mean_metrics"]
        print(
            f"Evaluation vs truth (mean across {summary['num_slices']} slices):\n"
            f"  Input (sharp) : MAE_all={base['mae_all']:.2f} HU, MAE_body={base.get('mae_body', float('nan')):.2f} HU, "
            f"MAE_mid[-200,200]={base.get('mae_mid_hu', float('nan')):.2f} HU\n"
            f"  Converted     : MAE_all={conv['mae_all']:.2f} HU, MAE_body={conv.get('mae_body', float('nan')):.2f} HU, "
            f"MAE_mid[-200,200]={conv.get('mae_mid_hu', float('nan')):.2f} HU"
        )
    return 0
