"""JSON tanımlı pipeline motoru.

Bir pipeline, sıralı adımlardan oluşan bir sözlüktür::

    {"name": "P-A", "steps": [
        {"op": "to_float"},
        {"op": "clahe", "params": {"clip_limit": 0.01, "kernel_size": 128}},
        {"op": "gaussian", "params": {"ksize": 5}},
        {"op": "threshold_otsu"},
        {"op": "opening", "params": {"radius": 3}},
        {"op": "watershed_split", "params": {"min_distance": 15}},
        {"op": "count", "params": {"min_area": 200}}]}

Motor, durum türlerini (image → mask → labels) denetler, maske aşamasından sonra etiketleme
adımı yoksa 8-komşu bağlı bileşen etiketlemesini otomatik ekler. Her adımın süresi ve
ara istatistikleri ``trace`` listesine yazılır. Süre yalnız işleme süresidir (I/O hariç).
"""
from __future__ import annotations

import copy
import json
import time

import cv2
import numpy as np

from .ops import OPS


def _stats(kind: str, x: np.ndarray) -> dict:
    if kind == "image":
        return {"mean": float(x.mean()), "p99": float(np.percentile(x[::4, ::4], 99))}
    if kind == "mask":
        n, _ = cv2.connectedComponents(x.astype(np.uint8), connectivity=8)
        return {"fg_ratio": float(x.mean()), "n_components": int(n - 1)}
    n = int(x.max())
    area = float((x > 0).sum() / n) if n else 0.0
    return {"n_objects": n, "mean_area": area}


def normalize_spec(spec: dict) -> dict:
    """Eksik ``to_float`` / etiketleme / sayım adımlarını tamamlar ve doğrular."""
    spec = copy.deepcopy(spec)
    steps = [dict(s, params=dict(s.get("params", {}))) for s in spec["steps"]]
    if not steps or steps[0]["op"] != "to_float":
        steps.insert(0, {"op": "to_float", "params": {}})
    state = "image"
    out = []
    for s in steps:
        if s["op"] not in OPS:
            raise KeyError(f"Bilinmeyen işlem: {s['op']}")
        op = OPS[s["op"]]
        if op.src == "mask" and op.dst == "mask" and state != "mask":
            raise ValueError(f"{s['op']} maske bekliyor (durum={state})")
        if op.src == "labels" and state == "mask":
            out.append({"op": "label", "params": {}})
            state = "labels"
        if op.src != state:
            raise ValueError(f"{s['op']} girdisi {op.src}, mevcut durum {state}")
        out.append(s)
        state = op.dst
    if state == "mask":
        out.append({"op": "label", "params": {}})
        state = "labels"
    if out[-1]["op"] != "count":
        out.append({"op": "count", "params": {"min_area": 0}})
    spec["steps"] = out
    return spec


def run_pipeline(spec: dict, img: np.ndarray, keep: bool = False, with_stats: bool = True) -> dict:
    """Pipeline'ı tek görüntüde çalıştırır.

    Dönüş: ``count``, ``labels``, ``time_ms`` (yalnız işlem süresi), ``trace`` (adım listesi),
    ``intermediates`` (keep=True ise her adım çıktısı).
    """
    spec = normalize_spec(spec)
    x = img
    trace, inter = [], []
    total = 0.0
    for i, s in enumerate(spec["steps"]):
        op = OPS[s["op"]]
        t0 = time.perf_counter()
        x = op.fn(x, **s["params"])
        dt = (time.perf_counter() - t0) * 1000.0
        total += dt
        rec = {"step": i, "op": s["op"], "kind": op.kind, "ms": round(dt, 3)}
        if with_stats:
            rec.update(_stats(op.dst, x))
        trace.append(rec)
        if keep:
            inter.append((s, op, x.copy() if hasattr(x, "copy") else x))
    return {"count": int(x.max()), "labels": x, "time_ms": total, "trace": trace,
            "intermediates": inter, "spec": spec}


# ----------------------------------------------------------------------------
# Açıklama yardımcıları (deney tablosu sütunları)
# ----------------------------------------------------------------------------
def _fmt_params(p: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in p.items())


def describe(spec: dict) -> dict:
    """Deney tablosu için Yoğunluk / Filtre / Segment. / Morfoloji / Ayırma / Param. sütunları."""
    spec = normalize_spec(spec)
    cols = {"intensity": [], "filter": [], "segmentation": [], "morphology": [], "splitting": []}
    params = []
    min_area = 0
    for s in spec["steps"]:
        op = OPS[s["op"]]
        if op.kind in cols:
            if op.kind == "splitting" and s["op"] == "label":
                continue
            if op.kind in ("intensity", "filter") and s["op"] in ("identity", "no_filter"):
                continue
            name = op.label_tr
            if s["op"] in ("erosion", "dilation", "opening", "closing"):
                name += f"(r={s['params'].get('radius', 3)})"
            cols[op.kind].append(name)
            if s["params"] and s["op"] not in ("erosion", "dilation", "opening", "closing"):
                params.append(f"{s['op']}: {_fmt_params(s['params'])}")
        if s["op"] == "count":
            min_area = s["params"].get("min_area", 0)
    out = {k: " → ".join(v) if v else "Yok" for k, v in cols.items()}
    out["params"] = "; ".join(params)
    out["min_area"] = min_area
    out["n_steps"] = sum(1 for s in spec["steps"] if s["op"] not in ("to_float", "label", "identity", "no_filter"))
    out["steps_json"] = json.dumps(spec["steps"], ensure_ascii=False)
    return out


def with_step(spec: dict, kind: str, new_steps: list[dict] | dict, name: str | None = None) -> dict:
    """Pipeline'da belirli türdeki adım(lar)ı yenileriyle değiştirir (tek faktör değişimi)."""
    if isinstance(new_steps, dict):
        new_steps = [new_steps]
    spec = copy.deepcopy(spec)
    steps = spec["steps"]
    idx = [i for i, s in enumerate(steps) if OPS[s["op"]].kind == kind]
    if idx:
        first = idx[0]
        steps = [s for i, s in enumerate(steps) if i not in idx]
        steps[first:first] = copy.deepcopy(new_steps)
    else:
        order = ["input", "intensity", "filter", "segmentation", "morphology", "splitting", "count"]
        pos = len(steps)
        for i, s in enumerate(steps):
            if order.index(OPS[s["op"]].kind) > order.index(kind):
                pos = i
                break
        steps[pos:pos] = copy.deepcopy(new_steps)
    spec["steps"] = steps
    if name:
        spec["name"] = name
    return spec
