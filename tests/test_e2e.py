"""Uçtan uca: ham kare → maske → nesne → öznitelik → tahmin zinciri kayıtlı sonuçları yeniden üretiyor mu?"""
import numpy as np
import pandas as pd
import pytest
from nucseq import config, features as F, io, model, segment

ROOT = config.ROOT
FRAMES = [("01", 3), ("02", 12), ("02", 30)]


@pytest.fixture(scope="module")
def tables():
    for p in ("cells.csv", "predictions.csv", "best_model.pth"):
        if not (ROOT / p).exists():
            pytest.skip(f"henüz üretilmedi: {p}")
    if not config.data_root().is_dir():
        pytest.skip("veri seti yok")
    return (pd.read_csv(ROOT / "cells.csv", dtype={"sequence": str}), pd.read_csv(ROOT / "predictions.csv", dtype={"sequence": str}))


@pytest.mark.parametrize("method", ["A", "B"])
@pytest.mark.parametrize("seq,frame", FRAMES)
def test_raw_to_prediction(tables, method, seq, frame):
    cells, pred = tables
    cfg = config.load()
    rg, img = cfg["intensity_range"], np.array(io.read_image(seq, frame))
    if method == "A":
        raw = segment.raw_mask_a(img, cfg["method_A"]["raw"])
    else:
        from nucseq import unet
        raw = unet.predict(unet.load(ROOT / "best_model.pth"), img, rg["lo"], rg["hi"])
    lab = segment.postprocess(raw, cfg[f"method_{method}"]["post"])
    saved = cells[(cells.method == method) & (cells.sequence == seq) & (cells.frame == frame)]
    x = pd.DataFrame(F.object_features(img, lab, rg["lo"], rg["hi"]))
    # B'de Colab (GPU) ile yerel CPU arasında tek tük sınır pikseli farkı olabilir
    tol = 1e-6 if method == "A" else 0.02
    assert len(x) == len(saved)
    np.testing.assert_allclose(x.shp_area.to_numpy(), saved.shp_area.to_numpy(), rtol=tol)
    np.testing.assert_allclose(x.int_mean.to_numpy(), saved.int_mean.to_numpy(), rtol=tol)
    # D15: modeli geliştirmeden yeniden kur, bu karenin tahminlerini karşılaştır
    q = cells[(cells.method == method) & (cells.valid == 1)]
    nc = model.NearestCentroid.fit(q[q.split == "dev"], F.SHAPE + F.NORM_TEXTURE)
    ok = saved.valid.to_numpy() == 1
    p = nc.predict(x[ok]).pred.to_numpy()
    r = pred[(pred.method == method) & (pred.experiment == "D15") & (pred.sequence == seq) & (pred.frame == frame)].pred_class.to_numpy(float)
    assert (p == r).mean() >= (1.0 if method == "A" else 0.95)
