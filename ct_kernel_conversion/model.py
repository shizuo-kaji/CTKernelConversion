"""PyTorch network definition and loader for Chainer-trained CT kernel weights."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHAINER_BN_EPS = 2e-5


class ResBlock(nn.Module):
    """Residual block matching Chainer's Conv-BN-ReLU-Conv-BN architecture."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.c0 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.norm0 = nn.BatchNorm2d(channels, eps=CHAINER_BN_EPS)
        self.c1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.norm1 = nn.BatchNorm2d(channels, eps=CHAINER_BN_EPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm0(self.c0(x)))
        h = self.norm1(self.c1(h))
        return h + x


class CBR(nn.Module):
    """Convolution + optional BatchNorm + activation + optional bilinear upsampling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ksize: int,
        stride: int,
        pad: int,
        norm: bool = True,
        activation: str = "relu",
        upsample: bool = False,
    ) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(in_channels, out_channels, kernel_size=ksize, stride=stride, padding=pad)
        self.n1 = nn.BatchNorm2d(out_channels, eps=CHAINER_BN_EPS) if norm else None
        self.activation = activation
        self.upsample = upsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(x)
        if self.n1 is not None:
            h = self.n1(h)
        if self.activation == "relu":
            h = F.relu(h)
        elif self.activation == "tanh":
            h = torch.tanh(h)
        elif self.activation != "none":
            raise ValueError(f"Unsupported activation: {self.activation}")
        if self.upsample:
            h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=True)
        return h


class CTKernelNet(nn.Module):
    """UNet-ResNet generator trained for sharp-to-soft CT kernel conversion."""

    def __init__(self) -> None:
        super().__init__()
        # Encoder: 1 -> 64 -> 128 -> 256, followed by 5 residual blocks
        self.c0 = CBR(1, 64, ksize=7, stride=1, pad=3)
        self.d1 = CBR(64, 128, ksize=3, stride=2, pad=1)
        self.d2 = CBR(128, 256, ksize=3, stride=2, pad=1)
        self.enc_r = nn.ModuleList([ResBlock(256) for _ in range(5)])

        # Decoder: 4 residual blocks + UNet skip concatenations + final 7x7 tanh head
        self.dec_r = nn.ModuleList([ResBlock(256) for _ in range(4)])
        self.ua1 = CBR(512, 128, ksize=3, stride=1, pad=1, upsample=True)
        self.ua2 = CBR(256, 64, ksize=3, stride=1, pad=1, upsample=True)
        self.ua3 = CBR(128, 128, ksize=3, stride=1, pad=1, upsample=False)
        self.ul = CBR(128, 1, ksize=7, stride=1, pad=3, norm=False, activation="tanh", upsample=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x.shape
        pad_h = (4 - height % 4) % 4
        pad_w = (4 - width % 4) % 4
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        e0 = self.c0(x)
        e1 = self.d1(e0)
        e2 = self.d2(e1)

        e = e2
        for block in self.enc_r:
            e = block(e)
        for block in self.dec_r:
            e = block(e)

        e = self.ua1(torch.cat([e, e2], dim=1))
        e = self.ua2(torch.cat([e, e1], dim=1))
        e = self.ua3(torch.cat([e, e0], dim=1))
        out = self.ul(e)

        if pad_h or pad_w:
            out = out[:, :, :height, :width]
        return out


def _copy_conv(layer: nn.Conv2d, weights: np.lib.npyio.NpzFile, prefix: str) -> None:
    layer.weight.data.copy_(torch.from_numpy(np.array(weights[f"{prefix}/W"], copy=True)))
    layer.bias.data.copy_(torch.from_numpy(np.array(weights[f"{prefix}/b"], copy=True)))


def _copy_bn(layer: nn.BatchNorm2d, weights: np.lib.npyio.NpzFile, prefix: str) -> None:
    layer.weight.data.copy_(torch.from_numpy(np.array(weights[f"{prefix}/gamma"], copy=True)))
    layer.bias.data.copy_(torch.from_numpy(np.array(weights[f"{prefix}/beta"], copy=True)))
    layer.running_mean.data.copy_(torch.from_numpy(np.array(weights[f"{prefix}/avg_mean"], copy=True)))
    layer.running_var.data.copy_(torch.from_numpy(np.array(weights[f"{prefix}/avg_var"], copy=True)))


def _copy_cbr(module: CBR, weights: np.lib.npyio.NpzFile, prefix: str) -> None:
    _copy_conv(module.c1, weights, f"{prefix}/c1/c")
    if module.n1 is not None:
        _copy_bn(module.n1, weights, f"{prefix}/n1")


def _copy_resblock(module: ResBlock, weights: np.lib.npyio.NpzFile, prefix: str) -> None:
    _copy_conv(module.c0, weights, f"{prefix}/c0/c")
    _copy_conv(module.c1, weights, f"{prefix}/c1/c")
    _copy_bn(module.norm0, weights, f"{prefix}/norm0")
    _copy_bn(module.norm1, weights, f"{prefix}/norm1")


def load_chainer_npz(
    enc_path: Union[str, Path],
    dec_path: Union[str, Path],
    map_location: Union[str, torch.device] = "cpu",
) -> CTKernelNet:
    """Load Chainer encoder/decoder ``.npz`` archives directly into a PyTorch ``CTKernelNet``."""
    model = CTKernelNet()
    with np.load(enc_path) as enc_w, np.load(dec_path) as dec_w:
        _copy_cbr(model.c0, enc_w, "c0")
        _copy_cbr(model.d1, enc_w, "d1")
        _copy_cbr(model.d2, enc_w, "d2")
        for idx, block in enumerate(model.enc_r):
            _copy_resblock(block, enc_w, f"r{idx}")

        for idx, block in enumerate(model.dec_r):
            _copy_resblock(block, dec_w, f"r{idx}")
        _copy_cbr(model.ua1, dec_w, "ua1")
        _copy_cbr(model.ua2, dec_w, "ua2")
        _copy_cbr(model.ua3, dec_w, "ua3")
        _copy_cbr(model.ul, dec_w, "ul")

    model.to(map_location)
    model.eval()
    return model


def load_model(
    weights_dir: Union[str, Path],
    variant: str = "full",
    device: Union[str, torch.device] = "cpu",
) -> CTKernelNet:
    """Load a ``full`` or ``partial`` kernel conversion model from ``weights_dir``."""
    if variant not in ("full", "partial"):
        raise ValueError(f"Unknown model variant '{variant}'. Expected 'full' or 'partial'.")

    wdir = Path(weights_dir)
    pt_path = wdir / f"{variant}.pt"
    if pt_path.is_file():
        model = CTKernelNet()
        state = torch.load(pt_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        return model

    enc_path = wdir / f"enc_{variant}.npz"
    dec_path = wdir / f"dec_{variant}.npz"
    if not enc_path.is_file() or not dec_path.is_file():
        raise FileNotFoundError(
            f"Weights for '{variant}' not found in '{wdir}'. "
            f"Expected '{pt_path.name}' or ('{enc_path.name}' and '{dec_path.name}')."
        )
    return load_chainer_npz(enc_path, dec_path, map_location=device)
