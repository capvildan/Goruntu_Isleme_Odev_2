"""F6–F7: 32 deneyin doğrulama ve test tahminleri, D12 seçimi, ön işleme tahminleri ve kilit (R-60 … R-66, R-93).

Test metriği hesaplanmaz. Çıktılar ``config.json`` ile birlikte BİRİNCİ commit'e girer.
"""
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from nucseq import config, features as F, io, lock, model
from nucseq.runlog import RunLogger

OUT = config.RESULTS / "classification"
KEY = ["method", "experiment", "split", "unit", "sample_id", "sequence", "frame", "object_id", "true_class", "pred_class",
       "dim", "d0", "d1", "n0", "n1", "mean_d0", "mean_d1", "reason"]


def cell_experiments(dev: pd.DataFrame, sel: pd.DataFrame) -> dict:
    I, S, T = F.INTENSITY, F.SHAPE, F.TEXTURE
    sets = dict(D01=I, D02=S, D03=T, D04=I + S, D05=I + T, D06=S + T, D07=I + S + T, D08=model.top(sel, 10),
                D09=model.top(sel, 5), D10=model.top(sel, 3))
    ex = {k: model.NearestCentroid.fit(dev, v) for k, v in sets.items()}
    ex["D11"] = model.Threshold.fit(dev, model.top(sel, 1)[0])
    ex["D15"] = model.NearestCentroid.fit(dev, S + F.NORM_TEXTURE)
    return ex


def cell_rows(name, mdl, q, method) -> pd.DataFrame:
    p = mdl.predict(q)
    return pd.DataFrame(dict(method=method, experiment=name, split=q.split, unit="çekirdek",
                             sample_id=[f"{method}/{s}/{f:03d}/{o}" for s, f, o in zip(q.sequence, q.frame, q.object_id)],
                             sequence=q.sequence, frame=q.frame, object_id=q.object_id, true_class=q.class_id,
                             pred_class=p.pred, dim=mdl.dim, d0=p.d0, d1=p.d1,
                             reason="tek eşik" if name == "D11" else "en yakın merkez"))


def vote_rows(name, cells: pd.DataFrame, method, dim) -> pd.DataFrame:
    """Kare listesi split.csv'den; nesnesi olmayan kare "karar yok" olarak korunur."""
    rows = []
    for g in ("val", "test"):
        for s, f in io.frames(g):
            q = cells[(cells.sequence == s) & (cells.frame == f)]
            v = model.vote(q.pred_class.to_numpy(), q.d0.to_numpy(), q.d1.to_numpy())
            rows.append(dict(method=method, experiment=name, split=g, unit="kare", sample_id=f"{method}/{s}/{f:03d}", sequence=s,
                             frame=f, true_class=config.CLASS[s], pred_class=v["pred"], dim=dim, n0=v["n0"], n1=v["n1"],
                             mean_d0=v["mean_d0"], mean_d1=v["mean_d1"], reason=v["reason"]))
    return pd.DataFrame(rows)


def frame_rows(name, mdl, q, method) -> pd.DataFrame:
    p = mdl.predict(q)
    empty = (q.n_valid == 0).to_numpy()
    d = pd.DataFrame(dict(method=method, experiment=name, split=q.split, unit="kare",
                          sample_id=[f"{method}/{s}/{f:03d}" for s, f in zip(q.sequence, q.frame)], sequence=q.sequence,
                          frame=q.frame, true_class=q.class_id, pred_class=p.pred.astype(object), dim=mdl.dim, d0=p.d0, d1=p.d1,
                          reason="en yakın merkez")).reset_index(drop=True)
    d.loc[empty, ["pred_class", "d0", "d1"]] = None
    d.loc[empty, "reason"] = "karar yok"
    return d


def main(run):
    guesses = config.RESULTS / "visual_guess" / "guesses.csv"
    if not guesses.exists():
        raise SystemExit("Önce insan görsel tahminleri kaydedilmeli (R-70): scripts/record_guesses.py")
    OUT.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(config.ROOT / "cells.csv", dtype={"sequence": str})
    frames = pd.read_csv(config.ROOT / "frames.csv", dtype={"sequence": str})
    sel = pd.read_csv(config.ROOT / "selection.csv")
    preds, d12, models, prep = [], [], {}, []
    for m in config.METHODS:
        q = cells[(cells.method == m) & (cells.valid == 1)]
        dev, ev = q[q.split == "dev"], q[q.split.isin(["val", "test"])]
        cs, fs = sel[(sel.method == m) & (sel.unit == "çekirdek")], sel[(sel.method == m) & (sel.unit == "kare")]
        ex = cell_experiments(dev, cs)
        cp = {k: cell_rows(k, v, ev, m) for k, v in ex.items()}
        # D12: doğrulama kare çoğunluk oyu BA'sı; eşitlikte daha az özellik
        cand = []
        for k in ("D08", "D09", "D10"):
            v = vote_rows("D12", cp[k], m, ex[k].dim)
            vv = v[v.split == "val"]
            r = model.class_metrics(vv.true_class, vv.pred_class)
            cand.append((r["balanced_accuracy"], -ex[k].dim, k, v))
            d12.append(dict(method=m, source=k, dim=ex[k].dim, val_balanced_accuracy=r["balanced_accuracy"], val_f1=r["f1"],
                            val_coverage=r["coverage"]))
        ba, _, src, v12 = max(cand, key=lambda t: (round(t[0], 12), t[1]))
        for r in d12[-3:]:
            r["selected"] = int(r["source"] == src)
        run.info(f"{m}-D12 kaynağı: {src} (doğrulama BA={ba:.4f})")
        fdev, fev = (frames[(frames.method == m) & (frames.split == "dev") & (frames.n_valid > 0)],
                     frames[(frames.method == m) & frames.split.isin(["val", "test"])])
        d13 = model.NearestCentroid.fit(fdev, F.frame_columns())
        d14 = model.NearestCentroid.fit(fdev, model.top(fs, 10))
        parts = [cp[f"D{i:02d}"] for i in range(1, 12)] + [v12, frame_rows("D13", d13, fev, m), frame_rows("D14", d14, fev, m),
                                                          cp["D15"], vote_rows("D16", cp["D15"], m, "D15")]
        preds += parts
        models[m] = {k: v.to_dict() for k, v in ex.items()} | dict(D12=dict(source=src), D13=d13.to_dict(), D14=d14.to_dict())
        # ön işleme kontrolü: maskeler sabit, ölçek ve merkezler sürüm içinde yeniden
        for ver in ("raw", "minmax", "clahe"):
            c = cells if ver == "raw" else pd.read_csv(config.RESULTS / "features" / f"cells_{ver}.csv", dtype={"sequence": str})
            c = c[(c.method == m) & (c.valid == 1)]
            nc = model.NearestCentroid.fit(c[c.split == "dev"], F.FEATURES)
            r = cell_rows("D07", nc, c[c.split.isin(["val", "test"])], m)
            r.insert(1, "version", ver)
            prep.append(r)
            if ver == "raw":
                assert (r.pred_class.to_numpy() == cp["D07"].pred_class.to_numpy()).all()
        for k, v in models[m].items():
            run.trace(method=m, experiment=k, **v)
    p = pd.concat(preds, ignore_index=True).reindex(columns=KEY)
    p.to_csv(config.ROOT / "predictions.csv", index=False, float_format="%.8g")
    pd.concat(prep, ignore_index=True).to_csv(OUT / "preprocessing_predictions.csv", index=False, float_format="%.8g")
    pd.DataFrame(d12).to_csv(OUT / "d12_selection.csv", index=False)
    Path(OUT / "models.json").write_text(json.dumps(models, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    config.update("classification", dict(rule="en yakın merkez, Öklid, z-puanı (ddof=0), eşitlikte sınıf 0",
                                         D12_source={m: models[m]["D12"]["source"] for m in models},
                                         D11={m: models[m]["D11"] for m in models}, no_decision="karar yok"))
    n = p.groupby(["method", "experiment", "split"]).size().unstack()
    run.info("Tahmin sayıları:\n" + n.to_string())
    assert len(n) == 32
    man = lock.write_manifest()
    run.info(f"Kilit manifesti yazıldı: predictions.csv {man['files']['predictions.csv'][:16]}…  → şimdi BİRİNCİ commit atılmalı")
    run.event("locked", files=man["files"], masks=man["masks_sha256"])


if __name__ == "__main__":
    with RunLogger("s07_predict_lock") as run:
        main(run)
