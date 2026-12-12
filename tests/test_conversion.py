"""Unit and end-to-end tests for CTKernelConversion."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pydicom
import torch

from ct_kernel_conversion import (
    KernelConverter,
    fuse_full_and_partial,
    load_model,
    weight_img_two,
)
from ct_kernel_conversion.cli import load_config, main as cli_main
from ct_kernel_conversion.dicom_io import compute_metrics, discover_dicoms, read_dicom_hu

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "weights"
SHARP_DIR = REPO_ROOT / "examples" / "sharp_kernel"
SOFT_DIR = REPO_ROOT / "examples" / "soft_kernel"
CHAINER_REF_FULL_DIR = (
    REPO_ROOT.parent.parent / "to_delete" / "kernel_conversion_repo_outputs" / "full"
)


class TestCTKernelConversion(unittest.TestCase):
    def test_chainer_weight_loading_and_shapes(self) -> None:
        for variant in ("full", "partial"):
            model = load_model(WEIGHTS_DIR, variant=variant, device="cpu")
            x_512 = torch.zeros((1, 1, 512, 512), dtype=torch.float32)
            with torch.inference_mode():
                y_512 = model(x_512)
            self.assertEqual(tuple(y_512.shape), (1, 1, 512, 512))
            self.assertTrue(torch.isfinite(y_512).all())

            # Non-multiple-of-4 spatial size should be padded and cropped cleanly
            x_odd = torch.zeros((1, 1, 130, 134), dtype=torch.float32)
            with torch.inference_mode():
                y_odd = model(x_odd)
            self.assertEqual(tuple(y_odd.shape), (1, 1, 130, 134))
            self.assertTrue(torch.isfinite(y_odd).all())

    def test_fusion_weighting_and_fov_preservation(self) -> None:
        vals = np.array([-500.0, -230.0, -200.0, -170.0, 0.0, 170.0, 200.0, 230.0, 500.0], dtype=np.float32)
        w_full, w_part = weight_img_two(vals, lower=-200.0, upper=200.0, transition_margin=30.0)
        np.testing.assert_allclose(w_full + w_part, 1.0, atol=1e-6)
        self.assertAlmostEqual(float(w_full[0]), 1.0, places=6)
        self.assertAlmostEqual(float(w_full[1]), 1.0, places=6)
        self.assertAlmostEqual(float(w_full[2]), 0.5, places=6)
        self.assertAlmostEqual(float(w_full[3]), 0.0, places=6)
        self.assertAlmostEqual(float(w_full[4]), 0.0, places=6)
        self.assertAlmostEqual(float(w_full[5]), 0.0, places=6)
        self.assertAlmostEqual(float(w_full[6]), 0.5, places=6)
        self.assertAlmostEqual(float(w_full[7]), 1.0, places=6)
        self.assertAlmostEqual(float(w_full[8]), 1.0, places=6)

        full_hu = np.full((3, 3), 800.0, dtype=np.float32)
        part_hu = np.full((3, 3), 0.0, dtype=np.float32)
        orig_hu = np.zeros((3, 3), dtype=np.float32)
        orig_hu[0, 0] = -2048.0
        fused = fuse_full_and_partial(full_hu, part_hu, orig_hu=orig_hu)
        self.assertEqual(float(fused[0, 0]), -2048.0)
        self.assertAlmostEqual(float(fused[1, 1]), 0.0, places=5)

    def test_chainer_reference_parity(self) -> None:
        if not CHAINER_REF_FULL_DIR.is_dir():
            self.skipTest(f"Chainer reference directory not present: {CHAINER_REF_FULL_DIR}")

        converter = KernelConverter(weights_dir=WEIGHTS_DIR, mode="full", device="cpu", preserve_fov_value=None)
        dicoms = discover_dicoms(SHARP_DIR)
        self.assertEqual(len(dicoms), 4)
        for abs_p, rel_p in dicoms:
            ref_path = CHAINER_REF_FULL_DIR / rel_p
            self.assertTrue(ref_path.is_file(), f"Missing reference slice: {ref_path}")
            _, sharp_hu = read_dicom_hu(abs_p)
            _, ref_hu = read_dicom_hu(ref_path)
            pred_hu = converter.convert_slice(sharp_hu)
            int_diff = np.abs(pred_hu.astype(np.int16).astype(np.int32) - ref_hu.astype(np.int32))
            self.assertLessEqual(int(int_diff.max()), 1, f"Max diff > 1 HU on {rel_p}")
            self.assertGreaterEqual(float((int_diff == 0).mean()), 0.999, f"Exact match < 99.9% on {rel_p}")

    def test_end_to_end_phantom_conversion_accuracy(self) -> None:
        converter = KernelConverter(weights_dir=WEIGHTS_DIR, mode="fused", device="auto")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "converted"
            summary = converter.convert_directory(
                input_path=SHARP_DIR,
                output_dir=out_dir,
                batch_size=2,
                truth_dir=SOFT_DIR,
            )
            self.assertEqual(summary["num_slices"], 4)
            self.assertGreater(summary["baseline_sharp_metrics"]["mae_all"], 35.0)
            self.assertLess(summary["mean_metrics"]["mae_all"], 8.0)
            self.assertLess(summary["mean_metrics"]["mae_mid_hu"], 12.0)

            for s_metrics in summary["slices"]:
                self.assertLess(s_metrics["mae_all"], 8.0)
                self.assertLess(s_metrics["mae_mid_hu"], 12.0)
                out_file = out_dir / s_metrics["file"]
                self.assertTrue(out_file.is_file())
                ds = pydicom.dcmread(str(out_file))
                self.assertEqual(ds.pixel_array.shape, (512, 512))

    def test_cli_modes_and_update_uid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            for mode in ("full", "partial"):
                out_m = base / mode
                rc = cli_main(["-i", str(SHARP_DIR), "-o", str(out_m), "--mode", mode, "--device", "cpu", "-b", "2"])
                self.assertEqual(rc, 0)
                self.assertEqual(len(discover_dicoms(out_m)), 4)

            out_fused = base / "fused_uid"
            rc = cli_main([
                "-i", str(SHARP_DIR),
                "-o", str(out_fused),
                "--mode", "fused",
                "--update-uid",
                "--save-intermediate",
                "--truth", str(SOFT_DIR),
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(len(discover_dicoms(out_fused / "_intermediate" / "full")), 4)
            self.assertEqual(len(discover_dicoms(out_fused / "_intermediate" / "partial")), 4)

            p1_a = pydicom.dcmread(str(out_fused / "phantom1" / "00000002.DCM"))
            p1_b = pydicom.dcmread(str(out_fused / "phantom1" / "00000016.DCM"))
            p2_a = pydicom.dcmread(str(out_fused / "phantom2" / "00000186.DCM"))
            p2_b = pydicom.dcmread(str(out_fused / "phantom2" / "00000355.DCM"))
            self.assertEqual(p1_a.SeriesInstanceUID, p1_b.SeriesInstanceUID)
            self.assertEqual(p2_a.SeriesInstanceUID, p2_b.SeriesInstanceUID)
            self.assertNotEqual(p1_a.SeriesInstanceUID, p2_a.SeriesInstanceUID)
            sops = {p1_a.SOPInstanceUID, p1_b.SOPInstanceUID, p2_a.SOPInstanceUID, p2_b.SOPInstanceUID}
            self.assertEqual(len(sops), 4)

    def test_cuda_cpu_parity(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        conv_cpu = KernelConverter(weights_dir=WEIGHTS_DIR, mode="fused", device="cpu")
        conv_gpu = KernelConverter(weights_dir=WEIGHTS_DIR, mode="fused", device="cuda")
        _, sharp_hu = read_dicom_hu(SHARP_DIR / "phantom1" / "00000002.DCM")
        out_cpu = conv_cpu.convert_slice(sharp_hu)
        out_gpu = conv_gpu.convert_slice(sharp_hu)
        max_diff = float(np.abs(out_cpu - out_gpu).max())
        self.assertLess(max_diff, 1e-2)

    def test_json_config_override_and_batch_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            bad_cfg = base / "bad.json"
            bad_cfg.write_text(json.dumps({"unknown_key": 123}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_cfg)

            cfg_path = base / "run.json"
            summary_path = base / "out" / "summary.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "input": str(SHARP_DIR),
                        "output": str(base / "out"),
                        "mode": "fused",
                        "device": "cpu",
                        "batch_size": 2,
                        "plot": True,
                        "truth": str(SOFT_DIR),
                        "summary_json": str(summary_path),
                    }
                ),
                encoding="utf-8",
            )
            # CLI --no-plot overrides plot=true in JSON; --mode full overrides mode=fused
            rc = cli_main(["--config", str(cfg_path), "--mode", "full", "--no-plot"])
            self.assertEqual(rc, 0)
            self.assertTrue(summary_path.is_file())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["mode"], "full")
            self.assertEqual(summary["num_slices"], 4)
            self.assertFalse((base / "out" / "_plots").exists())

            # Standalone convert.py script with --config
            out_script = base / "script_out"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "convert.py"),
                    "--config",
                    str(REPO_ROOT / "examples" / "config.json"),
                    "-i",
                    str(SHARP_DIR),
                    "-o",
                    str(out_script),
                    "--truth",
                    str(SOFT_DIR),
                    "--no-plot",
                    "--device",
                    "cpu",
                    "--summary-json",
                    str(out_script / "summary.json"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertTrue((out_script / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
