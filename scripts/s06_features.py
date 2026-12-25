"""F4–F5: cells.csv, frames.csv, GLCM ayar deneyi ve selection.csv (R-30 … R-55).

Seçim ve ayar istatistikleri yalnız geliştirme satırlarından hesaplanır.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from nucseq import config, features as F, io, model, segment
from nucseq.runlog import RunLogger

OUT = config.RESULTS / "features"
ID = ["method", "split", "sequence", "frame", "object_id", "class_id", "bbox_r0", "bbox_c0", "bbox_r1", "bbox_c1",
      "touches_border", "distorted", "valid"]


def tag(rows, method, s, f, lab):
    edge = segment.touches_border(lab)
    for r in rows:
        r.update(method=method, split=config.group_of(f), sequence=s, frame=f, class_id=config.CLASS[s],
                 touches_border=int(r["object_id"] in edge), distorted=int(r["shp_solidity"] < 0.80),
                 valid=int(r["object_id"] not in edge))
    return rows


def job(args):
    method, s, f, version = args
    cfg = config.CFG
    lab, img = io.read_objects(method, s, f).astype(np.int32), io.read_image(s, f)
    lo, hi, const = cfg["intensity_range"]["lo"], cfg["intensity_range"]["hi"], False
    if version != "raw":
        img, const = F.preprocess_version(img, version)
        lo, hi = 0.0, 1.0
    rows = tag(F.object_features(img, lab, lo, hi, with_norm=version == "raw"), method, s, f, lab)
    for r in rows:
        r["constant_frame"] = int(const)
    return rows


def job_glcm(args):
    method, s, f = args
    lab, img = io.read_objects(method, s, f).astype(np.int32), io.read_image(s, f)
    r = config.CFG["intensity_range"]
    out = []
    for levels, d in product((16, 32), (1, 2)):
        for o in tag(F.object_features(img, lab, r["lo"], r["hi"], levels=levels, distance=d, with_norm=False), method, s, f, lab):
            if o["valid"]:
                out.append(dict(method=method, sequence=s, frame=f, class_id=o["class_id"], levels=levels, distance=d,
                                usable=int(all(np.isfinite(o[t]) for t in F.TEXTURE)), **{t: o[t] for t in F.TEXTURE}))
    return out


def main(run):
    OUT.mkdir(parents=True, exist_ok=True)
    config.update("features", dict(bins=256, levels=32, distance=1, directions=[0, 45, 90, 135], entropy="log2",
                                   perimeter="skimage.regionprops.perimeter (4 komşuluklu sınır ağırlıklı kestirim)",
                                   zero_division="NA", ddof_pixel=0, ddof_fisher=1, skew_kurt="bias=False, fisher=True",
                                   preprocessing=dict(minmax="kare bazlı [0,1]", clahe=dict(clipLimit=2.0, tileGridSize=[8, 8])),
                                   selection=dict(epsilon=1e-12, spearman_max=0.90)))
    keys = [(m, s, f) for m in config.METHODS for s, f in io.frames()]
    with ProcessPoolExecutor(3) as ex:
        for v in ("raw", "minmax", "clahe"):
            d = pd.DataFrame(sum(ex.map(job, [(*k, v) for k in keys], chunksize=8), []))
            extra = ["glcm_directions", "constant_frame"] + (["norm_m", "norm_M"] if v == "raw" else [])
            d = d[ID + F.FEATURES + (F.NORM_TEXTURE if v == "raw" else []) + extra]
            d.to_csv(config.ROOT / "cells.csv" if v == "raw" else OUT / f"cells_{v}.csv", index=False, float_format="%.10g")
            run.info(f"{v}: {len(d)} nesne")
            if v == "raw":
                cells = d
        # GLCM ayar deneyi: geliştirmeden sekans başına üç kare
        rng = np.random.default_rng(config.SEED)
        sub = [(s, int(f)) for s in config.SEQUENCES
               for f in sorted(rng.choice([f for q, f in io.frames("dev") if q == s], 3, replace=False))]
        g = pd.DataFrame(sum(ex.map(job_glcm, [(m, s, f) for m in config.METHODS for s, f in sub]), []))
    cells = pd.read_csv(config.ROOT / "cells.csv", dtype={"sequence": str})
    counts = cells.groupby(["method", "split", "sequence"]).agg(n=("valid", "size"), valid=("valid", "sum"),
                                                                border=("touches_border", "sum"), distorted=("distorted", "sum"),
                                                                na_corr=("tex_correlation", lambda v: v.isna().sum()),
                                                                na_norm=("ntex_contrast", lambda v: v.isna().sum())).reset_index()
    counts.to_csv(OUT / "object_counts.csv", index=False)
    run.info("Nesne sayıları:\n" + counts.to_string())

    g.to_csv(OUT / "glcm_experiment_objects.csv", index=False, float_format="%.8g")
    rows = []
    for (m, L, d), q in g.groupby(["method", "levels", "distance"]):
        r = dict(method=m, levels=L, distance=d, frames=" ".join(f"{s}/{f:03d}" for s, f in sub), n=len(q), usable=int(q.usable.sum()))
        for t in ("tex_contrast", "tex_homogeneity"):
            v0, v1 = q[(q.class_id == 0)][t].dropna().to_numpy(), q[(q.class_id == 1)][t].dropna().to_numpy()
            fi, co = model.fisher_cohen(v0, v1)
            k = t[4:]
            r.update({f"{k}_01": v0.mean(), f"{k}_02": v1.mean(), f"{k}_fisher": fi, f"{k}_cohen_d": co})
        rows.append(r)
        run.trace(**r)
    pd.DataFrame(rows).to_csv(OUT / "glcm_experiment.csv", index=False)
    run.info("GLCM deneyi:\n" + pd.DataFrame(rows).drop(columns="frames").round(4).to_string())

    # kare özetleri: split.csv'deki her kare için satır (nesnesi olmayan karede NA)
    rows = []
    for m, s, f in keys:
        q = cells[(cells.method == m) & (cells.sequence == s) & (cells.frame == f) & (cells.valid == 1)]
        rows.append(dict(method=m, split=config.group_of(f), sequence=s, frame=f, class_id=config.CLASS[s], n_valid=len(q),
                         **F.frame_summary(q[F.FEATURES].to_numpy(float))))
    frames = pd.DataFrame(rows)
    frames.to_csv(config.ROOT / "frames.csv", index=False, float_format="%.10g")

    sel = []
    for m in config.METHODS:
        dv = cells[(cells.method == m) & (cells.split == "dev") & (cells.valid == 1)]
        fr = frames[(frames.method == m) & (frames.split == "dev") & (frames.n_valid > 0)]
        for unit, data, cols in (("çekirdek", dv, F.FEATURES), ("kare", fr, F.frame_columns())):
            t = model.rank_features(data, cols)
            t.insert(0, "family", t.feature.map(F.family)); t.insert(0, "unit", unit); t.insert(0, "method", m)
            sel.append(t)
            run.info(f"{m} {unit}: " + ", ".join(model.top(t, 10)))
    pd.concat(sel).to_csv(config.ROOT / "selection.csv", index=False, float_format="%.8g")
    run.event("selection_done")


if __name__ == "__main__":
    with RunLogger("s06_features") as run:
        main(run)
