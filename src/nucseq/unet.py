"""Öğretim elemanının verdiği U-Net'in yerel kopyası: ağırlık doğrulama ve süre ölçümü için.

Mimari ve ``predict`` mantığı ``UNet_Starter_v2.ipynb`` ile aynıdır (haricî kod: ders başlangıç defteri).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList([block(a, b) for a, b in [(1, 16), (16, 32), (32, 64), (64, 128)]])
        self.pool = nn.MaxPool2d(2)
        self.bridge = block(128, 256)
        sizes = [128, 64, 32, 16]
        self.up = nn.ModuleList([nn.ConvTranspose2d(2 * b, b, 2, 2) for b in sizes])
        self.decoder = nn.ModuleList([block(2 * b, b) for b in sizes])
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        skips = []
        for enc in self.encoder:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for up, dec, skip in zip(self.up, self.decoder, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.out(x)


def load(path) -> UNet:
    m = UNet()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def predict(model: UNet, x: np.ndarray, lo: float, hi: float, patch: int = 256, batch: int = 8) -> np.ndarray:
    """1024×1024 kareyi 16 yamaya böler, olasılık ≥ 0,50 maskesini özgün boyutta geri kurar."""
    h, w = x.shape
    x = np.pad(x, ((0, -h % patch), (0, -w % patch)), mode="edge")
    t = ((torch.from_numpy(x.copy()).float()[None] - lo) / (hi - lo)).clamp(0, 1)
    t = t.unfold(1, patch, patch).unfold(2, patch, patch).reshape(-1, 1, patch, patch)
    out = [(model(t[j:j + batch].contiguous(memory_format=torch.channels_last)).sigmoid() >= 0.5).numpy()
           for j in range(0, len(t), batch)]
    cols = x.shape[1] // patch
    m = np.concatenate(out).reshape(-1, cols, patch, patch).transpose(0, 2, 1, 3).reshape(-1, cols * patch)
    return m[:h, :w]
