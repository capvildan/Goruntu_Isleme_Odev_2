"""Yapılandırılmış koşu kaydı (log + trace).

Her script şu şekilde çalışır::

    with RunLogger("s05_experiments", params={...}) as run:
        run.info("mesaj")
        run.event("experiment_done", exp_id="E03", mae=1.2)
        run.trace(image="t012", step="gaussian", ms=3.1, fg_ratio=0.18)

Çıktılar ``logs/runs/<YYYYmmdd-HHMMSS>_<stage>/`` altında:
``run.log`` (metin), ``events.jsonl``, ``trace.jsonl``, ``meta.json``; ayrıca
``logs/runs_index.csv`` dizinine bir satır eklenir.
"""
from __future__ import annotations

import csv
import json
import logging
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import config


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.REPO_ROOT,
                             capture_output=True, text=True, encoding="utf-8", timeout=10)
        return out.stdout.strip() or "none"
    except Exception:
        return "none"


def package_versions() -> dict:
    import importlib
    names = ["numpy", "scipy", "cv2", "skimage", "matplotlib", "pandas", "tifffile", "torch"]
    vers = {}
    for n in names:
        try:
            vers[n] = importlib.import_module(n).__version__
        except Exception:
            vers[n] = None
    return vers


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    return str(o)


class RunLogger:
    INDEX_FIELDS = ["run_id", "stage", "started_at", "duration_s", "status", "git_commit",
                    "n_events", "n_traces", "seed"]

    def __init__(self, stage: str, params: dict | None = None):
        self.stage = stage
        self.params = params or {}
        self.started = datetime.now()
        self.run_id = f"{self.started:%Y%m%d-%H%M%S}_{stage}"
        self.dir: Path = config.LOGS_DIR / "runs" / self.run_id
        self.n_events = 0
        self.n_traces = 0
        self._t0 = 0.0

    # --- bağlam yöneticisi -------------------------------------------------
    def __enter__(self) -> "RunLogger":
        config.ensure_dirs()
        self.dir.mkdir(parents=True, exist_ok=True)
        self._t0 = time.perf_counter()
        self.logger = logging.getLogger(self.run_id)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(self.dir / "run.log", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        self.logger.handlers = [fh, sh]
        self._events = open(self.dir / "events.jsonl", "w", encoding="utf-8")
        self._traces = open(self.dir / "trace.jsonl", "w", encoding="utf-8")
        self.meta = {
            "run_id": self.run_id, "stage": self.stage, "started_at": self.started.isoformat(timespec="seconds"),
            "seed": config.SEED, "git_commit": git_commit(), "python": platform.python_version(),
            "platform": platform.platform(), "packages": package_versions(), "params": self.params,
        }
        self._write_meta()
        self.info(f"Koşu başladı: {self.run_id} (seed={config.SEED}, commit={self.meta['git_commit']})")
        self.event("run_start", params=self.params)
        return self

    def __exit__(self, exc_type, exc, tb):
        duration = time.perf_counter() - self._t0
        status = "ok" if exc_type is None else f"error:{exc_type.__name__}"
        if exc_type is not None:
            self.logger.error(f"Hata: {exc!r}")
        self.event("run_end", status=status, duration_s=round(duration, 3))
        self.info(f"Koşu bitti: durum={status}, süre={duration:.2f} s, olay={self.n_events}, iz={self.n_traces}")
        self._events.close()
        self._traces.close()
        self.meta.update({"duration_s": round(duration, 3), "status": status,
                          "n_events": self.n_events, "n_traces": self.n_traces})
        self._write_meta()
        self._append_index(duration, status)
        for h in list(self.logger.handlers):
            h.close()
        self.logger.handlers = []
        return False

    # --- API ---------------------------------------------------------------
    def info(self, msg: str) -> None:
        self.logger.info(msg)

    def warning(self, msg: str) -> None:
        self.logger.warning(msg)
        self.event("warning", message=msg)

    def event(self, kind: str, **data) -> None:
        rec = {"ts": datetime.now().isoformat(timespec="milliseconds"), "kind": kind, **data}
        self._events.write(json.dumps(rec, ensure_ascii=False, default=_json_default) + "\n")
        self.n_events += 1

    def trace(self, **data) -> None:
        self._traces.write(json.dumps(data, ensure_ascii=False, default=_json_default) + "\n")
        self.n_traces += 1

    def artifact(self, path: Path | str, description: str = "") -> None:
        p = Path(path)
        try:
            rel = p.resolve().relative_to(config.REPO_ROOT)
        except ValueError:
            rel = p
        self.event("artifact", path=str(rel).replace("\\", "/"), description=description)

    # --- yardımcılar ---------------------------------------------------------
    def _write_meta(self) -> None:
        with open(self.dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2, default=_json_default)

    def _append_index(self, duration: float, status: str) -> None:
        idx = config.LOGS_DIR / "runs_index.csv"
        new = not idx.exists()
        with open(idx, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.INDEX_FIELDS)
            if new:
                w.writeheader()
            w.writerow({"run_id": self.run_id, "stage": self.stage,
                        "started_at": self.started.isoformat(timespec="seconds"),
                        "duration_s": round(duration, 3), "status": status,
                        "git_commit": self.meta["git_commit"], "n_events": self.n_events,
                        "n_traces": self.n_traces, "seed": config.SEED})
