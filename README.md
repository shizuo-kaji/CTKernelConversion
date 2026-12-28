# CTKernelConversion

> **Interactive Web Demo (client-side, zero installation):** [https://shizuo-kaji.github.io/CTKernelConversion/](https://shizuo-kaji.github.io/CTKernelConversion/)  
> Inspect sharp-kernel edge overshoot, correlated quantum noise, soft-kernel smoothing, 1D HU line profiles, and radial 2D FFT power spectra / MTF on a deterministic synthetic chest CT phantom (or your own local PNG/JPEG/WebP image, processed entirely in the browser). Note: the browser demo uses a linear Wiener / frequency-matched 2D FFT filter for pedagogy; the Python package below runs the trained PyTorch UNet-ResNet generators.

![CTKernelConversion pipeline: sharp-kernel input through dual full-range and partial-range UNet-ResNet generators, smooth HU-range fusion, and soft-kernel output evaluation](docs/assets/scheme.svg)

PyTorch implementation for converting **sharp-kernel** reconstructed chest CT images into **soft-kernel** equivalents using deep learning-based image-to-image translation.

This is the official companion repository for:
> Naoya Tanabe, Shizuo Kaji (equal contribution), Hiroshi Shima, Yusuke Shiraishi, Tomoki Maetani, Tsuyoshi Oguma, Susumu Sato, and Toyohiro Hirai,
> **Kernel Conversion for Robust Quantitative Measurements of Archived Chest Computed Tomography Using Deep Learning-Based Image-to-Image Translation**,
> *Frontiers in Artificial Intelligence*, 4:769557 (2022). DOI: [10.3389/frai.2021.769557](https://doi.org/10.3389/frai.2021.769557)

## What Changed in v2.0

- **Migrated from legacy Chainer to PyTorch (`torch >= 2.0`)**: Runs on modern Python (3.9–3.13+), modern NVIDIA GPUs (CUDA), Apple Silicon (MPS), and CPU without needing Chainer/CuPy.
- **Direct loading of original trained weights**: Reads the published Chainer `.npz` archives (`weights/enc_full.npz`, `weights/dec_full.npz`, `weights/enc_partial.npz`, `weights/dec_partial.npz`) directly into PyTorch with `< 1 HU` numerical difference from the original Chainer outputs.
- **Single-command pipeline**: Combines the `full` model (`[-2048, 4000] HU`), `partial` model (`[-300, 300] HU`), and smooth HU-range fusion into a single CLI command (`ct-kernel-convert` or `python convert.py`).

## Installation

```bash
git clone https://github.com/shizuo-kaji/CTKernelConversion.git
cd CTKernelConversion
pip install -e .
```

To also run `demo.ipynb` or generate evaluation comparison plots (`--plot`):

```bash
pip install -e ".[plot]"
```

## Quick Start

Demo phantom DICOM slices (Aquilion PRIME, `FC51` sharp kernel vs `FC13` soft kernel) are provided under `examples/`:

```bash
ct-kernel-convert -i examples/sharp_kernel -o converted --truth examples/soft_kernel
```

Or run directly without installing the console script:

```bash
python convert.py -i examples/sharp_kernel -o converted --truth examples/soft_kernel
```

This preserves the directory structure of `examples/sharp_kernel` under `converted/`, converts all slices on GPU (or CPU automatically), and reports quantitative Mean Absolute Error (MAE) against `examples/soft_kernel`.

### Phantom Benchmark

Evaluating the 4 included phantom slices (`examples/sharp_kernel` vs `examples/soft_kernel`):

| Slice | Sharp Input MAE (All / [-200, 200] HU) | Converted Fused MAE (All / [-200, 200] HU) |
| :--- | :---: | :---: |
| `phantom1/00000002.DCM` | 35.54 / 64.23 HU | 6.16 / 9.99 HU |
| `phantom1/00000016.DCM` | 44.35 / 83.62 HU | 7.14 / 11.48 HU |
| `phantom2/00000186.DCM` | 39.72 / 50.48 HU | 6.68 / 9.74 HU |
| `phantom2/00000355.DCM` | 38.55 / 50.60 HU | 6.62 / 8.54 HU |

## How Fusion Works

Two UNet-ResNet generators are combined in Hounsfield Units (HU):
1. **Full-range model** (`weights/*_full.npz`): trained with `[-2048, 4000] HU` clipping to cover lung parenchyma, air, and bone.
2. **Partial-range model** (`weights/*_partial.npz`): trained with `[-300, 300] HU` clipping for higher fidelity in soft-tissue and airway walls.
3. **Smooth blending**: blending weights are evaluated on the partial-model predicted intensity; inside `[-200, 200] HU` (with linear transition ramps of `±30 HU`), the partial model dominates, and outside that range, the full model dominates. Outside-FOV pixels (`-2048 HU` by default) are preserved verbatim.

## CLI Options & JSON Configuration

You can pass settings via CLI flags, a JSON config file (`-c / --config`), or both (explicit CLI flags override values in `config.json`):

```bash
# Run the full benchmark batch using the example JSON config
ct-kernel-convert --config examples/config.json
# or standalone without editable install:
python convert.py --config examples/config.json

# Override output folder and execution device from CLI
ct-kernel-convert --config examples/config.json -o converted_cpu --device cpu
```

```text
ct-kernel-convert -i <input> -o <output> [options]
```

- `-c, --config`: Path to a JSON configuration file (see [examples/config.json](examples/config.json)).
- `-i, --input`: Input DICOM file or directory (searched recursively for `.dcm` / `.DCM`).
- `-o, --output`: Output directory (preserves input subdirectory layout).
- `--mode {fused,full,partial}`: Model mode (default: `fused`).
- `--device {auto,cpu,cuda,mps,...}`: Execution device (default: `auto`).
- `-b, --batch-size`: Inference batch size (default: `4`).
- `--update-uid` / `--no-update-uid`: Assign fresh `SeriesInstanceUID` (per folder) and `SOPInstanceUID` (per slice) for PACS/viewer compatibility.
- `--save-intermediate` / `--no-save-intermediate`: Save `full` and `partial` intermediate DICOMs under `<output>/_intermediate/`.
- `-t, --truth`: Reference soft-kernel directory for MAE/RMSE evaluation.
- `-p, --plot` / `--no-plot`: Save error histograms, difference maps, and HU histograms under `<output>/_plots/` (requires `--truth` and `matplotlib`).
- `--summary-json`: Optional path to export per-slice and mean evaluation metrics as JSON.

See [demo.ipynb](demo.ipynb) for an interactive walkthrough of the fusion curves, slice comparisons, and JSON batch configuration.

## Python API

```python
from ct_kernel_conversion import KernelConverter

converter = KernelConverter(mode="fused", device="auto")
converter.convert_directory("path/to/sharp_dicoms", "path/to/output", batch_size=8)

# Or convert a single 2D HU numpy array directly:
# soft_hu = converter.convert_slice(sharp_hu)
```

## Repository Layout

```text
CTKernelConversion/
├── .github/workflows/      # GitHub Pages deployment workflow
├── ct_kernel_conversion/   # PyTorch package (model, fusion, DICOM I/O, pipeline, CLI)
├── docs/                   # Zero-build interactive web demo & pipeline scheme SVG
├── weights/                # Pretrained full & partial encoder/decoder .npz weights
├── examples/               # Sample sharp/soft phantom DICOM slices and config.json
├── tests/                  # Unit & end-to-end verification tests
├── CITATION.cff            # Citation metadata
├── convert.py              # Standalone batch CLI script
├── demo.ipynb              # Explanatory tutorial & runnable demo notebook
├── pyproject.toml
├── LICENSE
└── README.md
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Citation

If you use this software in your research, please cite:

```bibtex
@article{tanabe2022kernel,
  title={Kernel Conversion for Robust Quantitative Measurements of Archived Chest Computed Tomography Using Deep Learning-Based Image-to-Image Translation},
  author={Tanabe, Naoya and Kaji, Shizuo and Shima, Hiroshi and Shiraishi, Yusuke and Maetani, Tomoki and Oguma, Tsuyoshi and Sato, Susumu and Hirai, Toyohiro},
  journal={Frontiers in Artificial Intelligence},
  volume={4},
  pages={769557},
  year={2022},
  doi={10.3389/frai.2021.769557}
}
```

And the underlying image-to-image translation method:
- Shizuo Kaji and Satoshi Kida, *Overview of image-to-image translation using deep neural networks: denoising, super-resolution, modality-conversion, and reconstruction in medical imaging*, Radiological Physics and Technology, 12(3), 235–248 (2019), [arXiv:1905.08603](https://arxiv.org/abs/1905.08603).

## AI Assistance

Portions of the repository modernization, interactive browser demonstration under `docs/`, and pipeline diagram (`docs/assets/scheme.svg`) were prepared with AI coding assistance and reviewed by the repository maintainer.

## License

MIT License (see [LICENSE](LICENSE)).
