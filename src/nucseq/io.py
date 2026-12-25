"""Görüntü, referans ve bölünme okuma.

Test karelerinin GT/ST/TRA içeriği, tahminler kaydedilip commit edilmeden okunamaz. Envanter adımı
(iz kesişimi ve anotasyon kapsamı) bunun açık istisnasıdır ve ``inventory_access`` ile çalışır.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from . import config

_ACCESS = {"test": False}


def _grant() -> None:  # yalnız lock.verify_and_grant çağırır
    _ACCESS["test"] = True


def test_access() -> bool:
    return _ACCESS["test"]


@contextmanager
def inventory_access():
    """Yalnız s01 envanteri: kimlik sayımı ve kapsam. Kalite metriği hesaplanmaz."""
    old = _ACCESS["test"]
    _ACCESS["test"] = True
    try:
        yield
    finally:
        _ACCESS["test"] = old


def image_path(seq: str, frame: int) -> Path:
    return config.data_root() / seq / f"t{frame:03d}.tif"


def label_path(seq: str, frame: int, kind: str) -> Path:
    folder, name = {"GT": ("GT/SEG", "man_seg"), "ST": ("ST/SEG", "man_seg"),
                    "TRA": ("GT/TRA", "man_track")}[kind]
    return config.data_root() / f"{seq}_{folder}" / f"{name}{frame:03d}.tif"


@lru_cache(maxsize=32)
def _read(path: Path) -> np.ndarray:
    a = tifffile.imread(path)
    a.setflags(write=False)
    return a


def read_image(seq: str, frame: int) -> np.ndarray:
    return _read(image_path(seq, frame))


def read_label(seq: str, frame: int, kind: str) -> np.ndarray | None:
    """GT, ST veya TRA etiket haritası; dosya yoksa ``None``."""
    if config.group_of(frame) == "test" and not test_access():
        raise PermissionError(f"Test referansı kilitli: {seq}/{frame:03d} {kind}")
    p = label_path(seq, frame, kind)
    return _read(p) if p.exists() else None


def load_split() -> pd.DataFrame:
    return pd.read_csv(config.ROOT / "split.csv", dtype={"sequence": str})


def frames(group: str | None = None) -> list[tuple[str, int]]:
    """``split.csv`` üzerinden (sekans, kare) listesi; ``None`` → tamponlar hariç hepsi."""
    s = load_split()
    s = s[s.split != "buffer"] if group is None else s[s.split == group]
    return list(zip(s.sequence, s.frame.astype(int)))


def labels_path(method: str, seq: str, frame: int) -> Path:
    return config.MASKS / method / seq / f"t{frame:03d}.tif"


def read_objects(method: str, seq: str, frame: int) -> np.ndarray:
    """Son işlemden geçmiş, etiketli nesne haritası."""
    return tifffile.imread(labels_path(method, seq, frame))


def write_objects(method: str, seq: str, frame: int, labels: np.ndarray) -> None:
    p = labels_path(method, seq, frame)
    p.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(p, labels.astype(np.uint16), compression="zlib")
