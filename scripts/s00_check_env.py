"""F0: ortam, LaTeX ve veri seti denetimi (AC-0.1 … AC-0.3)."""
import importlib
import platform
import subprocess
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import _bootstrap  # noqa: F401
from nucseq import config
from nucseq.runlog import RunLogger

PACKAGES = ["numpy", "scipy", "cv2", "skimage", "matplotlib", "seaborn", "pandas", "PIL", "tifffile",
            "imagecodecs", "plotly", "torch", "nbconvert", "nbformat", "pytest", "fitz"]


def ensure_data(run) -> None:
    root = config.data_root()
    if not root.is_dir():
        archive = root.parent / "Fluo-N2DH-GOWT1.zip"
        root.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            run.info(f"İndiriliyor: {config.CFG['dataset']['url']}")
            urlretrieve(config.CFG["dataset"]["url"], archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(root.parent)
    for s in config.SEQUENCES:
        n = {k: len(list((root / p).glob("*.tif"))) for k, p in
             {"ham": s, "ST": f"{s}_ST/SEG", "GT/SEG": f"{s}_GT/SEG", "TRA": f"{s}_GT/TRA"}.items()}
        run.info(f"Sekans {s}: {n}")
        run.event("dataset", sequence=s, **n)
        assert n["ham"] == n["ST"] == n["TRA"] == config.N_FRAMES


def check_latex(run) -> None:
    exe = config.ROOT / "tools" / "tectonic" / "tectonic.exe"
    if not exe.exists():
        run.warning("tectonic bulunamadı (yalnız rapor derlemesi için gerekli)")
        return
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / "t.tex"
        t.write_text(r"\documentclass[conference]{IEEEtran}\usepackage{booktabs}\begin{document}"
                     r"\title{t}\maketitle x\end{document}", encoding="utf-8")
        r = subprocess.run([str(exe), str(t)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert r.returncode == 0 and t.with_suffix(".pdf").exists(), r.stderr
    run.info("tectonic + IEEEtran derlemesi başarılı")


if __name__ == "__main__":
    with RunLogger("s00_check_env") as run:
        for p in PACKAGES:
            v = getattr(importlib.import_module(p), "__version__", "?")
            run.info(f"{p:12s} {v}")
            run.event("package", name=p, version=v)
        import torch
        run.info(f"İşlemci: {platform.processor()} | torch iş parçacığı: {torch.get_num_threads()} | CUDA: {torch.cuda.is_available()}")
        ensure_data(run)
        check_latex(run)
