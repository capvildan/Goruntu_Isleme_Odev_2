"""F3: A için ham maske + son işlem, B için son işlem seçimi (R-10, R-11, R-20, R-21).

Yalnız 32 doğrulama karesi kullanılır. Seçim ölçütü tarama başlamadan sabitlenmiştir:
    1. TRA işaretlerine göre nesne F1'inin kare ortalaması (yüksek)   2. sayım MAE (düşük)
    3. doğrulama ST Dice (yüksek)                                      4. listedeki sıra
F1 birinci ölçüttür, çünkü sayım MAE'sinde kaçırılan ve fazladan bulunan nesneler birbirini götürebilir
(vizede gözlenen telafi etkisi). Parametreler sekansa göre ayrılmaz.

Kullanım: s03_tune_postprocess.py A | B
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby, product

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from nucseq import config, io, ops, segment
from nucseq.runlog import RunLogger
from PIL import Image

OUT = config.RESULTS / "segmentation"
VIZE_RAW = dict(he_bins=256, gauss_ksize=0, block_size=151, c=0.05)
VIZE_POST = dict(open_radius=3, min_distance=25, smooth_sigma=2.0, min_area=100)
# İlk koşuda (Gauss 0/5/9, blok 151/251, c 0.05-0.15, alan <= 800) en iyi ayar ızgara kenarında çıktı;
# ızgara bir kez dışa genişletildi. İlk koşunun kaydı logs/runs altındadır.
RAW_GRID = [(0, 151, 0.05), *product((9, 15), (151, 251, 351), (0.03, 0.05, 0.10))]
AREAS = (100, 300, 500, 800, 1200)


def score(lab, seq, frame) -> dict:
    m = segment.marker_match(lab, io.read_label(seq, frame, "TRA"))
    m.pop("assign")
    m["error"] = m["n_pred"] - m["n_ref"]
    m["dice_st"] = segment.pixel_metrics(lab, io.read_label(seq, frame, "ST"))["dice"]
    return m


def with_areas(mask, post, areas, seq, frame, tag) -> list[dict]:
    """Pahalı kısmı bir kez hesaplar, en küçük alanı sonradan uygular."""
    base = segment.postprocess(mask, {**post, "min_area": 0})
    return [{**tag, **post, "min_area": a, "sequence": seq, "frame": frame,
             **score(ops.count(base, min_area=a), seq, frame)} for a in areas]


def job_a_raw(key):
    seq, f = key
    x = ops.hist_equalize(ops.to_float(io.read_image(seq, f)), nbins=256)
    rows = []
    for (g, b), cfgs in groupby(RAW_GRID, key=lambda v: v[:2]):
        y = ops.gaussian(x, ksize=g) if g else x
        t = ops.filters.threshold_local(y, block_size=b, method="gaussian", offset=0)
        for _, _, c in cfgs:
                rows += with_areas(y > t + c, {k: v for k, v in VIZE_POST.items() if k != "min_area"}, AREAS, seq, f,
                                   dict(gauss_ksize=g, block_size=b, c=c))
    return rows


def job_a_post(args):
    (seq, f), raw = args
    mask = segment.raw_mask_a(io.read_image(seq, f), raw)
    rows = []
    for r, md in product((2, 3, 5, 7), (0, 15, 25, 35)):
        rows += with_areas(mask, dict(open_radius=r, min_distance=md, smooth_sigma=2.0), AREAS, seq, f, {})
    return rows


def job_b_post(key):
    seq, f = key
    mask = np.array(Image.open(config.COLAB / "binary" / seq / f"t{f:03d}.png")) > 0
    rows = []
    for r, md in product((0, 1, 3, 5), (0, 15, 25, 35)):
        rows += with_areas(mask, dict(open_radius=r, min_distance=md, smooth_sigma=2.0), AREAS, seq, f, {})
    return rows


def summarize(rows: list[dict], keys: list[str]) -> pd.DataFrame:
    d = pd.DataFrame(rows)
    d["abs_error"] = d.error.abs()
    g = d.groupby(keys, sort=False)
    t = g.agg(f1=("f1", "mean"), mae=("abs_error", "mean"), bias=("error", "mean"), dice_st=("dice_st", "mean"),
              merged=("merged", "sum"), missed=("missed", "sum"), split=("split", "sum"), spurious=("spurious", "sum"),
              n_frames=("frame", "size")).reset_index()
    t["rmse"] = np.sqrt(g.error.apply(lambda e: (e ** 2).mean()).to_numpy())
    for s in config.SEQUENCES:
        q = d[d.sequence == s].groupby(keys, sort=False)
        t[f"f1_{s}"], t[f"mae_{s}"] = q.f1.mean().to_numpy(), q.abs_error.mean().to_numpy()
    t["selected"] = 0
    best = t.assign(i=range(len(t)), f=t.f1.round(6)).sort_values(["f", "mae", "dice_st", "i"],
                                                                 ascending=[False, True, False, True]).index[0]
    t.loc[best, "selected"] = 1
    return t


def clean(d: dict) -> dict:
    return {k: (int(v) if float(v).is_integer() and k not in ("c", "smooth_sigma") else float(v)) for k, v in d.items()}


def main(run, method):
    OUT.mkdir(parents=True, exist_ok=True)
    val = io.frames("val")
    assert len(val) == 32
    post_keys = ["open_radius", "min_distance", "smooth_sigma", "min_area"]
    with ProcessPoolExecutor(2) as ex:
        if method == "A":
            raw_keys = ["gauss_ksize", "block_size", "c"]
            t = summarize(sum(ex.map(job_a_raw, val), []), raw_keys + post_keys)
            t.to_csv(OUT / "tuning_A_raw.csv", index=False)
            run.info("Ham maske taraması (ilk 8):\n" + t.sort_values("f1", ascending=False).head(8).to_string())
            best = t[t.selected == 1].iloc[0]
            raw = {"he_bins": 256, **clean(best[raw_keys].to_dict())}
            p = summarize(sum(ex.map(job_a_post, [(k, raw) for k in val]), []), post_keys)
            vize = t[(t.gauss_ksize == 0) & (t.block_size == 151) & (t.c == 0.05) & (t.min_area == 100)].iloc[0]
        else:
            raw = dict(source="colab/binary", threshold=0.5)
            p = summarize(sum(ex.map(job_b_post, val), []), post_keys)
    p.to_csv(OUT / f"tuning_{method}_post.csv", index=False)
    run.info("Son işlem taraması (ilk 8):\n" + p.sort_values("f1", ascending=False).head(8).to_string())
    sel = p[p.selected == 1].iloc[0]
    cols = ["f1", "f1_01", "f1_02", "mae", "mae_01", "mae_02", "rmse", "bias", "dice_st", "merged", "missed", "split", "spurious"]
    cfg = dict(raw=raw, post=clean(sel[post_keys].to_dict()), selected_on="32 doğrulama karesi",
               rule="nesne F1 (TRA) → sayım MAE → ST Dice", val={c: round(float(sel[c]), 4) for c in cols})
    if method == "A":
        cfg["vize_setting"] = dict(raw=VIZE_RAW, post=VIZE_POST, val={c: round(float(vize[c]), 4) for c in cols})
        run.info(f"Vize ayarı : {cfg['vize_setting']['val']}")
    run.info(f"Seçilen    : {cfg['raw']} {cfg['post']} {cfg['val']}")
    config.update(f"method_{method}", cfg)
    run.event("tuned", method=method, **cfg)


if __name__ == "__main__":
    m = sys.argv[1]
    with RunLogger(f"s03_tune_{m}") as run:
        main(run, m)
