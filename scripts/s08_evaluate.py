"""F8: kilit sonrası test ölçütleri, üç kontrol incelemesi, hata listesi ve B1–B4 bonusları.

Başlamadan önce tahmin commit'ini ve SHA-256 özetlerini doğrular; hiçbir modeli test verisine göre değiştirmez.
"""
import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from nucseq import config, features as F, io, lock, model, segment
from nucseq.runlog import RunLogger

SEG, CLS, CTL, BON = (config.RESULTS / d for d in ("segmentation", "classification", "controls", "bonus"))
BOUNDARY = ["shp_area", "shp_perimeter", "shp_circularity", "int_mean", "tex_contrast", "int_entropy"]
CM = ["n0", "n1", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "coverage", "c00", "c01", "c0_none", "c10",
      "c11", "c1_none"]


def raw_mask(method, s, f, cfg):
    if method == "A":
        return segment.raw_mask_a(io.read_image(s, f), cfg["method_A"]["raw"])
    from PIL import Image
    return np.array(Image.open(config.COLAB / "binary" / s / f"t{f:03d}.png")) > 0


# ------------------------------------------------------------------ segmentasyon ve sayım
def segmentation(run, cfg):
    obj = pd.read_csv(SEG / "objects.csv", dtype={"sequence": str}).set_index(["method", "sequence", "frame"])
    cov = pd.read_csv(config.RESULTS / "inventory" / "gt_coverage.csv", dtype={"sequence": str}).set_index(["sequence", "frame"]).status
    rows, errors = [], []
    for s, f in io.frames():
        st, gt, tra = (io.read_label(s, f, k) for k in ("ST", "GT", "TRA"))
        full = gt is not None and cov[s, f] == "tam"
        for m in config.METHODS:
            lab = io.read_objects(m, s, f).astype(np.int64)
            raw = raw_mask(m, s, f, cfg)
            px, pre = segment.pixel_metrics(lab, st), segment.pixel_metrics(raw, st)
            g = segment.pixel_metrics(lab, gt) if full else dict.fromkeys(("dice", "iou", "precision", "recall"), np.nan)
            mk = segment.marker_match(lab, tra)
            best = segment.best_iou(lab, gt) if gt is not None else {}
            o = obj.loc[(m, s, f)]
            rows.append(dict(method=m, split=config.group_of(f), sequence=s, frame=f, n_pred=mk["n_pred"], n_ref=mk["n_ref"],
                             error=mk["n_pred"] - mk["n_ref"], **{f"{k}_st": v for k, v in px.items()},
                             dice_st_raw=pre["dice"], iou_st_raw=pre["iou"], gt_status=cov.get((s, f), "yok"),
                             **{f"{k}_gt": v for k, v in g.items()}, gt_objects=len(best),
                             gt_detected=sum(v >= 0.5 for v in best.values()),
                             gt_mean_iou=np.mean(list(best.values())) if best else np.nan,
                             object_f1=mk["f1"], tp=mk["tp"], merged=mk["merged"], missed=mk["missed"], split_parts=mk["split"],
                             spurious=mk["spurious"], ms_raw=o.ms_raw, ms_post=o.ms_post, ms_total=o.ms_total))
            errors += error_objects(m, s, f, lab, tra, mk)
            run.trace(**rows[-1])
    d = pd.DataFrame(rows)
    d.to_csv(config.ROOT / "segmentation.csv", index=False, float_format="%.8g")
    pd.DataFrame(errors).to_csv(CTL / "error_objects.csv", index=False)
    out = []
    for (m, g), q0 in d.groupby(["method", "split"]):
        for s in (*config.SEQUENCES, "toplam"):
            q = q0 if s == "toplam" else q0[q0.sequence == s]
            r = dict(method=m, split=g, sequence=s, n_frames=len(q), n_gt_full=int((q.gt_status == "tam").sum()),
                     n_gt_objects=int(q.gt_objects.sum()))
            for c in ("dice_st", "iou_st", "precision_st", "recall_st", "dice_st_raw", "dice_gt", "iou_gt", "precision_gt",
                      "recall_gt", "object_f1", "ms_raw", "ms_post", "ms_total"):
                r[c] = q[c].mean()
            r["dice_st_std"] = q.dice_st.std(ddof=0)
            r["gt_object_iou"] = segment.ratio((q.gt_mean_iou * q.gt_objects).sum(), q.gt_objects.sum())
            r["gt_detected"] = segment.ratio(q.gt_detected.sum(), q.gt_objects.sum())
            r.update(segment.count_summary(q.error), n_ref_total=int(q.n_ref.sum()), n_pred_total=int(q.n_pred.sum()))
            r.update({c: int(q[c].sum()) for c in ("merged", "missed", "split_parts", "spurious")})
            out.append(r)
    t = pd.DataFrame(out)
    t.to_csv(SEG / "summary.csv", index=False, float_format="%.8g")
    run.info("Segmentasyon (test):\n" + t[t.split == "test"].round(3).T.to_string())
    return d


def error_objects(m, s, f, lab, tra, mk) -> list[dict]:
    """Birleşme, parçalanma, fazladan ve kaçırma örneklerinin kutuları (hata galerisi için)."""
    if config.group_of(f) != "test":
        return []
    out = []

    def add(kind, mask, ident):
        r, c = np.nonzero(mask)
        out.append(dict(method=m, kind=kind, sequence=s, frame=f, ident=int(ident), area=int(mask.sum()), r0=int(r.min()),
                        c0=int(c.min()), r1=int(r.max()) + 1, c1=int(c.max()) + 1))
    by = {}
    for t, j in mk["assign"].items():
        by.setdefault(j, []).append(t)
    for t in by.pop(0, []):
        add("kaçırma", tra == t, t)
    for j, ts in by.items():
        if len(ts) > 1:
            add("birleşme", lab == j, j)
    for j in set(range(1, int(lab.max()) + 1)) - set(by):
        o = lab == j
        add("parçalanma" if (tra[o] > 0).any() else "fazladan", o, j)
    return out


# ------------------------------------------------------------------ sınıflandırma
def classification(run):
    p = pd.read_csv(config.ROOT / "predictions.csv", dtype={"sequence": str})
    rows = []
    for (m, e, g), q in p.groupby(["method", "experiment", "split"]):
        r = model.class_metrics(q.true_class, q.pred_class)
        rows.append(dict(method=m, experiment=e, split=g, unit=q.unit.iloc[0], dim=q["dim"].iloc[0], **{k: r[k] for k in CM}))
        run.trace(**rows[-1])
    t = pd.DataFrame(rows).sort_values(["split", "method", "experiment"], ascending=[False, True, True])
    t.to_csv(config.ROOT / "metrics.csv", index=False, float_format="%.8g")
    run.info("Dengeli doğruluk:\n" + t.pivot_table(index="experiment", columns=["split", "method"], values="balanced_accuracy").round(4).to_string())
    return p, t


# ------------------------------------------------------------------ kontroller
def control_visual(run, p):
    d = config.RESULTS / "visual_guess"
    k = pd.read_csv(d / "key.csv", dtype=str).merge(pd.read_csv(d / "guesses.csv", dtype=str), on="code")
    k["frame"] = k.frame.astype(int)
    k["true_class"], k["human"] = k.sequence.map(config.CLASS), k.guess.map(config.CLASS)
    for m in config.METHODS:
        q = p[(p.method == m) & (p.experiment == "D12")].set_index(["sequence", "frame"]).pred_class
        k[f"{m}_D12"] = [q.get((s, f), np.nan) for s, f in zip(k.sequence, k.frame)]
    k.to_csv(CTL / "visual_guess_comparison.csv", index=False)
    t = pd.DataFrame([dict(source=n, n=len(k), **{c: model.class_metrics(k.true_class, k[v])[c] for c in ("accuracy", "balanced_accuracy", "f1")})
                      for n, v in (("İnsan", "human"), ("A-D12", "A_D12"), ("B-D12", "B_D12"))])
    t.to_csv(CTL / "visual_guess_summary.csv", index=False)
    run.info("Görsel tahmin:\n" + t.to_string())


def control_preprocessing(run):
    q = pd.read_csv(CLS / "preprocessing_predictions.csv", dtype={"sequence": str})
    t = pd.DataFrame([dict(method=m, version=v, split=g, **{k: r[k] for k in CM}) for (m, v, g), d in q.groupby(["method", "version", "split"])
                      for r in [model.class_metrics(d.true_class, d.pred_class)]])
    t.to_csv(CTL / "preprocessing.csv", index=False, float_format="%.8g")
    run.info("Ön işleme:\n" + t.pivot_table(index=["method", "split"], columns="version", values="balanced_accuracy").round(4).to_string())


def gt_links() -> pd.DataFrame:
    """GT bulunan (tampon dışı) karelerde her yöntemin nesnelerinin GT çekirdeklerine bire bir ataması."""
    rows = []
    for s, f in io.frames():
        gt = io.read_label(s, f, "GT")
        if gt is None:
            continue
        links = {m: {g: (o, i) for g, o, i in segment.iou_match(io.read_objects(m, s, f).astype(np.int64), gt)} for m in config.METHODS}
        for g in np.unique(gt[gt > 0]):
            r = dict(split=config.group_of(f), sequence=s, frame=f, gt_id=int(g))
            for m in config.METHODS:
                r[f"{m}_object"], r[f"{m}_iou"] = links[m].get(int(g), (0, np.nan))
            rows.append(r)
    return pd.DataFrame(rows)


def gt_features() -> pd.DataFrame:
    rg, rows = config.CFG["intensity_range"], []
    for s, f in io.frames():
        gt = io.read_label(s, f, "GT")
        if gt is None:
            continue
        for r in F.object_features(io.read_image(s, f), gt.astype(np.int32), rg["lo"], rg["hi"], with_norm=False):
            rows.append(dict(method="GT", split=config.group_of(f), sequence=s, frame=f, class_id=config.CLASS[s], **r))
    return pd.DataFrame(rows)


def control_boundary(run, links, gtf, cells):
    both = links[(links.A_object > 0) & (links.B_object > 0)]
    ref = gtf.set_index(["sequence", "frame", "object_id"])
    ob = {m: cells[cells.method == m].set_index(["sequence", "frame", "object_id"]) for m in config.METHODS}
    rows = []
    for r in both.itertuples():
        for m in config.METHODS:
            for c in BOUNDARY:
                v0, v1 = ref.at[(r.sequence, r.frame, r.gt_id), c], ob[m].at[(r.sequence, r.frame, getattr(r, f"{m}_object")), c]
                rows.append(dict(method=m, split=r.split, sequence=r.sequence, frame=r.frame, gt_id=r.gt_id, iou=getattr(r, f"{m}_iou"),
                                 feature=c, gt=v0, value=v1, signed=v1 - v0, abs_diff=abs(v1 - v0),
                                 rel_diff=abs(v1 - v0) / abs(v0) if v0 else np.nan))
    d = pd.DataFrame(rows)
    d.to_csv(CTL / "boundary_objects.csv", index=False, float_format="%.8g")
    out = []
    for scope, q in (("test", d[d.split == "test"]), ("tümü", d)):
        t = q.groupby(["feature", "method"], sort=False).agg(n=("gt", "size"), gt_mean=("gt", "mean"), mean_abs=("abs_diff", "mean"),
                                                             median_abs=("abs_diff", "median"), bias=("signed", "mean"),
                                                             median_rel=("rel_diff", "median"), mean_iou=("iou", "mean")).reset_index()
        t.insert(0, "scope", scope)
        out.append(t)
    t = pd.concat(out)
    t.to_csv(CTL / "boundary_summary.csv", index=False, float_format="%.8g")
    n = pd.DataFrame([dict(split=g, sequence=s, gt=len(q), matched_A=int((q.A_object > 0).sum()), matched_B=int((q.B_object > 0).sum()),
                           matched_both=int(((q.A_object > 0) & (q.B_object > 0)).sum())) for (g, s), q in links.groupby(["split", "sequence"])])
    n.to_csv(CTL / "boundary_counts.csv", index=False)
    run.info("Sınır hatası:\n" + t.round(4).to_string() + "\n" + n.to_string())


# ------------------------------------------------------------------ bonuslar
def metrics_row(q, **tag):
    r = model.class_metrics(q.true_class, q.pred_class)
    return dict(**tag, **{k: r[k] for k in ("n0", "n1", "accuracy", "balanced_accuracy", "precision", "recall", "f1")})


def bonus1(run, links, gtf, cells):
    """Aynı GT çekirdekleri (kapsamı doğrulanmış bölgeler); her maske kendi geliştirme merkezleriyle D07."""
    rows, sets = [], {"GT": gtf}
    for m in config.METHODS:
        q = links[links[f"{m}_object"] > 0][["sequence", "frame", "gt_id", f"{m}_object"]].rename(columns={f"{m}_object": "object_id"})
        sets[m] = q.merge(cells[(cells.method == m) & (cells.valid == 1)], on=["sequence", "frame", "object_id"])
    for name in ("A", "B", "GT"):
        q = sets[name]
        dev, te = q[q.split == "dev"], q[q.split == "test"]
        if dev.groupby("class_id").size().reindex([0, 1]).fillna(0).min() >= 2 and te.class_id.nunique() == 2:
            nc = model.NearestCentroid.fit(dev, F.FEATURES)
            r, dim = pd.DataFrame(dict(true_class=te.class_id, pred_class=nc.predict(te).pred)), nc.dim
        else:                                                      # sınıflardan biri yoksa merkez tanımsız: NA
            r, dim = pd.DataFrame(dict(true_class=te.class_id, pred_class=np.nan)), 0
        k = lambda d, s: d[d.sequence == s]  # noqa: E731
        rows.append(metrics_row(r, mask=name, dim=dim, **{f"{g}_{u}_{s}": (len(k(d, s)) if u == "nuclei" else k(d, s).frame.nunique())
                                                            for g, d in (("dev", dev), ("test", te)) for u in ("frames", "nuclei") for s in config.SEQUENCES}))
    t = pd.DataFrame(rows)
    t.loc[t.dim == 0, ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]] = np.nan
    t.to_csv(BON / "b1_reference_masks.csv", index=False, float_format="%.8g")
    run.info("B1:\n" + t.round(4).T.to_string())


def d07(p, m, g="test"):
    return p[(p.method == m) & (p.experiment == "D07") & (p.split == g)].set_index(["sequence", "frame", "object_id"])


def bonus2(run, links, p):
    q = links[(links.split == "test") & (links.A_object > 0) & (links.B_object > 0)].copy()
    q["true_class"] = q.sequence.map(config.CLASS)
    for m in config.METHODS:
        k = d07(p, m).pred_class
        q[m] = [k.get((s, f, o), np.nan) for s, f, o in zip(q.sequence, q.frame, q[f"{m}_object"])]
    n_all, q = len(q), q.dropna(subset=["A", "B"])
    a, b = q.A == q.true_class, q.B == q.true_class
    rows = []
    for m in config.METHODS:
        k = d07(p, m)
        rows += [metrics_row(k, method=m, subset="tüm nesneler"), metrics_row(q.assign(pred_class=q[m]), method=m, subset="ortak GT çekirdekleri")]
    pd.DataFrame(rows).to_csv(BON / "b2_common_nuclei.csv", index=False, float_format="%.8g")
    c = dict(n_common=n_all, n_scored=len(q), both_correct=int((a & b).sum()), only_A=int((a & ~b).sum()), only_B=int((~a & b).sum()),
             both_wrong=int((~a & ~b).sum()))
    pd.DataFrame([c]).to_csv(BON / "b2_agreement.csv", index=False)
    run.info("B2:\n" + pd.DataFrame(rows).round(4).to_string() + f"\n{c}")


def bonus3(run, frames, mt):
    rows = []
    for s, f in io.frames():
        x = io.read_image(s, f)
        union = (io.read_objects("A", s, f) > 0) | (io.read_objects("B", s, f) > 0)
        bg = x[segment.background(union)]
        rg = config.CFG["intensity_range"]
        rows.append(dict(split=config.group_of(f), sequence=s, frame=f, class_id=config.CLASS[s], full_mean=float(x.mean()), bg_pixels=int(bg.size),
                         **{"bg_" + k: v for k, v in F.intensity_features(bg, rg["lo"], rg["hi"]).items()}))
    d = pd.DataFrame(rows)
    for m in config.METHODS:
        q = frames[frames.method == m][["sequence", "frame", "int_mean__mean"]].rename(columns={"int_mean__mean": f"nuc_{m}"})
        d = d.merge(q, on=["sequence", "frame"])
    d.to_csv(BON / "b3_frame_inputs.csv", index=False, float_format="%.8g")
    out = []
    for name, cols in (("Tam kare ortalaması", ["full_mean"]), ("Arka plan (8 ölçü)", ["bg_" + k for k in F.INTENSITY]),
                       ("Çekirdek ortalaması (A)", ["nuc_A"]), ("Çekirdek ortalaması (B)", ["nuc_B"])):
        nc = model.NearestCentroid.fit(d[(d.split == "dev") & d[cols].notna().any(axis=1)], cols)
        for g in ("val", "test"):
            q = d[d.split == g]
            r = nc.predict(q)
            out.append(metrics_row(pd.DataFrame(dict(true_class=q.class_id, pred_class=r.pred)), input=name, split=g, dim=nc.dim))
    for r in mt[mt.experiment == "D13"].itertuples():
        out.append(dict(input=f"{r.method}-D13 (72 özet)", split=r.split, dim=r.dim, n0=r.n0, n1=r.n1, accuracy=r.accuracy,
                        balanced_accuracy=r.balanced_accuracy, precision=r.precision, recall=r.recall, f1=r.f1))
    t = pd.DataFrame(out)
    t.to_csv(BON / "b3_background.csv", index=False, float_format="%.8g")
    run.info("B3:\n" + t.round(4).to_string())


def bonus4(run, p):
    dev_ids = {s: set() for s in config.SEQUENCES}
    for s, f in io.frames("dev"):
        t = io.read_label(s, f, "TRA")
        dev_ids[s] |= set(np.unique(t[t > 0]).tolist())
    rows, tracks = [], []
    for s in config.SEQUENCES:
        ids = set()
        for q, f in io.frames("test"):
            if q == s:
                t = io.read_label(s, f, "TRA")
                ids |= set(np.unique(t[t > 0]).tolist())
        tracks.append(dict(sequence=s, test_tracks=len(ids), seen_in_dev=len(ids & dev_ids[s]), percent=100 * len(ids & dev_ids[s]) / len(ids)))
    for m in config.METHODS:
        pred, link, unmatched, ref = d07(p, m), {}, 0, 0
        for s, f in io.frames("test"):
            ov = segment.overlap(io.read_label(s, f, "TRA").astype(np.int64), io.read_objects(m, s, f).astype(np.int64))
            pairs = sorted(((int(ov[t, o]), int(t), int(o)) for t, o in zip(*np.nonzero(ov)) if t and o), key=lambda v: (-v[0], v[1], v[2]))
            n_ref, ut, uo = int((ov[1:].sum(1) > 0).sum()), set(), set()
            for _, t, o in pairs:
                if t not in ut and o not in uo:
                    ut.add(t); uo.add(o); link[s, f, o] = t
            ref += n_ref
            unmatched += n_ref - len(ut)
        q = pred[pred.index.isin(link)].copy()
        q["track"] = [link[k] for k in q.index]
        q["seen"] = [t in dev_ids[k[0]] for k, t in zip(q.index, q.track)]
        for name, z in (("eşleşen tüm nesneler", q), ("ortak izler çıkarılınca", q[~q.seen])):
            rows.append(metrics_row(z, method=m, subset=name, tra_markers=ref, unmatched_markers=unmatched,
                                    unique_tracks=len({(k[0], t) for k, t in zip(z.index, z.track)})))
    pd.DataFrame(tracks).to_csv(BON / "b4_tracks.csv", index=False, float_format="%.6g")
    pd.DataFrame(rows).to_csv(BON / "b4_repeated_tracks.csv", index=False, float_format="%.8g")
    run.info("B4:\n" + pd.DataFrame(tracks).to_string() + "\n" + pd.DataFrame(rows).round(4).to_string())


def main(run):
    for d in (SEG, CLS, CTL, BON):
        d.mkdir(parents=True, exist_ok=True)
    commit = lock.verify_and_grant()
    run.info(f"Kilit doğrulandı: tahmin commit'i {commit}")
    run.event("lock_verified", commit=commit)
    cfg = config.load()
    segmentation(run, cfg)
    p, mt = classification(run)
    cells = pd.read_csv(config.ROOT / "cells.csv", dtype={"sequence": str})
    frames = pd.read_csv(config.ROOT / "frames.csv", dtype={"sequence": str})
    control_visual(run, p)
    control_preprocessing(run)
    links = gt_links()
    links.to_csv(CTL / "gt_links.csv", index=False, float_format="%.6g")
    gtf = gt_features()
    control_boundary(run, links, gtf, cells)
    bonus1(run, links, gtf, cells)
    bonus2(run, links, p)
    bonus3(run, frames, mt)
    bonus4(run, p)


if __name__ == "__main__":
    with RunLogger("s08_evaluate") as run:
        main(run)
