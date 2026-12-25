"""Proje sabitleri ve dizinler. Bütün parametreler kökteki ``config.json`` dosyasından okunur."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ROOT
RESULTS = ROOT / "results"
LOGS_DIR = ROOT / "logs"
CHARTS = ROOT / "figures" / "charts"
DIAGRAMS = ROOT / "figures" / "diagrams"
PRIVATE = ROOT / "figures" / "private"      # veri görüntüsü içerir, git dışı
MASKS = ROOT / "masks"                      # etiketli nesne haritaları, git dışı
COLAB = ROOT / "colab"                      # Colab ZIP içeriği, git dışı
GENERATED = ROOT / "report" / "generated"

CONFIG_PATH = ROOT / "config.json"


def load() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def update(section: str, value) -> None:
    """``config.json`` içindeki tek bir bölümü yazar (diğerlerine dokunmaz)."""
    cfg = load()
    cfg[section] = value
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


CFG = load()
SEED: int = CFG["seed"]
assert SEED == int(CFG["student"]["number"][-5:]) + 2026, "Seed formülü yönergeyle uyuşmuyor"

SEQUENCES = CFG["dataset"]["sequences"]
CLASS = CFG["dataset"]["class_of_sequence"]
METHODS = ("A", "B")
GROUPS = ("dev", "val", "test")
N_FRAMES = 92


def data_root() -> Path:
    env = os.environ.get(CFG["dataset"]["env_var"])
    return Path(env) if env else ROOT / CFG["dataset"]["root"]


def group_of(frame: int) -> str:
    for g in GROUPS:
        a, b = CFG["split"][g]
        if a <= frame <= b:
            return g
    return "buffer"


def ensure_dirs() -> None:
    for d in (RESULTS, LOGS_DIR, CHARTS, DIAGRAMS, PRIVATE, MASKS, COLAB, GENERATED):
        d.mkdir(parents=True, exist_ok=True)
