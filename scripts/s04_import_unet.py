"""F2: Colab nihai ZIP'ini içe aktarır ve yönergedeki eğitim koşullarına uyduğunu doğrular (R-12 … R-19)."""
import json
import shutil
import zipfile

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from nucseq import config, io
from nucseq.runlog import RunLogger
from PIL import Image

if __name__ == "__main__":
    with RunLogger("s04_import_unet") as run:
        zips = sorted(config.COLAB.glob("UNet_final_*.zip"), key=lambda p: p.stat().st_mtime)
        if zips:
            with zipfile.ZipFile(zips[-1]) as z:
                assert all(".." not in n and not n.startswith(("/", "\\")) for n in z.namelist())
                z.extractall(config.COLAB)
            run.info(f"Açıldı: {zips[-1].name}")
        c = json.loads((config.COLAB / "config.json").read_text(encoding="utf-8"))
        expect = dict(seed=config.SEED, pilot=False, patch=256, batch=8, max_epochs=30, patience=5, lr=0.001, threshold=0.5,
                      lo=config.CFG["intensity_range"]["lo"], hi=config.CFG["intensity_range"]["hi"])
        for k, v in expect.items():
            assert c[k] == v, f"{k}: beklenen {v}, gelen {c[k]}"
        assert {tuple(k) for k in c["train"]} == set(io.frames("dev")) and {tuple(k) for k in c["val"]} == set(io.frames("val"))
        tr = pd.read_csv(config.COLAB / "training.csv")
        assert tr.epoch.tolist() == list(range(1, len(tr) + 1))
        assert int(tr.loc[tr.val_dice.idxmax(), "epoch"]) == c["best_epoch"]
        assert len(tr) == 30 or len(tr) - c["best_epoch"] == 5
        for s, f in io.frames():
            m = np.array(Image.open(config.COLAB / "binary" / s / f"t{f:03d}.png"))
            assert m.shape == (1024, 1024) and set(np.unique(m)) <= {0, 255}
        assert len(list((config.COLAB / "binary").rglob("*.png"))) == 164
        shutil.copy2(config.COLAB / "training.csv", config.ROOT / "training.csv")
        shutil.copy2(config.COLAB / "best_model.pth", config.ROOT / "best_model.pth")
        out = config.RESULTS / "unet"
        out.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "validation.csv", "hardware.json", "timing.csv", "split.csv"):
            if (config.COLAB / f).exists():
                shutil.copy2(config.COLAB / f, out / f"colab_{f}")
        hw = json.loads((config.COLAB / "hardware.json").read_text(encoding="utf-8")) if (config.COLAB / "hardware.json").exists() else {}
        config.update("unet_training", {k: c[k] for k in ("seed", "patch", "batch", "max_epochs", "patience", "lr", "threshold",
                                                          "lo", "hi", "torch", "device", "best_epoch", "val_dice", "seconds")}
                      | dict(epochs_run=len(tr), reference="ST", loss="BCEWithLogits + Dice", optimizer="Adam", hardware=hw))
        run.info(f"Eğitim: {len(tr)} epoch, seçilen {c['best_epoch']}, val ST Dice {c['val_dice']:.4f}, {c['seconds']} s, {hw.get('gpu')}")
        for r in tr.to_dict("records"):
            run.trace(**r)
        run.event("unet_imported", best_epoch=c["best_epoch"], val_dice=c["val_dice"], hardware=hw)
