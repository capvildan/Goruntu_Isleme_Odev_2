"""İki aşamalı test kaydı (R-93): tahminler ve ayarlar commit edilmeden test referansları açılmaz."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime

from . import config, io

MANIFEST = config.RESULTS / "lock" / "manifest.json"
FILES = ["config.json", "split.csv", "training.csv", "cells.csv", "frames.csv", "selection.csv", "predictions.csv",
         "results/classification/preprocessing_predictions.csv", "results/visual_guess/guesses.csv"]


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def masks_digest() -> str:
    """Etiketli nesne haritalarının (git dışı) toplu özeti."""
    h = hashlib.sha256()
    for p in sorted(config.MASKS.rglob("*.tif")):
        h.update(p.relative_to(config.MASKS).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True, encoding="utf-8",
                          check=True).stdout.strip()


def write_manifest() -> dict:
    m = dict(created_at=datetime.now().isoformat(timespec="seconds"), seed=config.SEED,
             files={f: sha256(config.ROOT / f) for f in FILES}, masks_sha256=masks_digest())
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return m


def lock_commit() -> str:
    return git("log", "-1", "--format=%H", "--", "results/lock/manifest.json")


def verify_and_grant() -> str:
    """Manifest commit edilmiş ve dosyalar değişmemişse test referanslarını açar; commit kimliğini döndürür."""
    commit = lock_commit() if MANIFEST.exists() else ""
    if not commit:
        raise PermissionError("Önce tahminleri kilitleyip commit edin (s07).")
    dirty = git("status", "--porcelain", "--", *FILES, "results/lock/manifest.json")
    if dirty:
        raise PermissionError("Kilitli dosyalar değişmiş:\n" + dirty)
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    bad = [f for f, h in m["files"].items() if sha256(config.ROOT / f) != h]
    if bad:
        raise PermissionError(f"SHA-256 uyuşmuyor: {bad}")
    if config.MASKS.exists() and any(config.MASKS.rglob("*.tif")) and masks_digest() != m["masks_sha256"]:
        raise PermissionError("Nesne haritaları kilitten sonra değişmiş.")
    io._grant()
    return commit
