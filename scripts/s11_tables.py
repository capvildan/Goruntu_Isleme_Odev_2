"""F9: rapor tabloları ve sayıları (report/generated). Rapordaki her ölçüm buradan gelir.

Sayılar ``\\V{anahtar}`` ile çağrılır; anahtarlar report/generated/values.tex içindedir.
"""
import _bootstrap  # noqa: F401
import re

import numpy as np
import pandas as pd
from nucseq import config, features as F, lock
from nucseq.runlog import RunLogger

G, R, ROOT = config.GENERATED, config.RESULTS, config.ROOT
V: dict[str, str] = {}
GN = {"dev": "Geliştirme", "val": "Doğrulama", "test": "Test"}
EX = [f"D{i:02d}" for i in range(1, 17)]


def rd(p):
    return pd.read_csv(ROOT / p, dtype={"sequence": str})


def num(x, k=3):
    return "NA" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{k}f}"


def sig(x, k=3):
    """Büyüklüğe göre okunur sayı."""
    if not np.isfinite(x):
        return "NA"
    a = abs(x)
    return f"{x:.0f}" if a >= 1000 else f"{x:.1f}" if a >= 100 else f"{x:.2f}" if a >= 1 else f"{x:.{k}f}"


def tex(name, cols, head, rows, mid=()):
    body = [r"\begin{tabular}{" + cols + "}", r"\toprule", *([head] if isinstance(head, str) else head), r"\midrule"]
    for i, r in enumerate(rows):
        if i in mid:
            body.append(r"\midrule")
        body.append(re.sub(r"(?<![\w$-])-(?=\d)", "$-$", " & ".join(map(str, r))) + r" \\")
    (G / f"{name}.tex").write_text("\n".join(body + [r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")


def put(key, v, k=3):
    V[key] = v if isinstance(v, str) else str(int(v)) if isinstance(v, (int, np.integer)) else num(float(v), k)


# ------------------------------------------------------------------ veri
def data_tables():
    s, c = rd("split.csv"), rd("results/features/object_counts.csv")
    rows = []
    for g in ("dev", "val", "test"):
        for q in config.SEQUENCES:
            d = s[(s.split == g) & (s.sequence == q)]
            n = {m: c[(c.method == m) & (c.split == g) & (c.sequence == q)].iloc[0] for m in "AB"}
            full = int((d.gt_coverage == "tam").sum())
            viz = int((d.vize_group.fillna("") != "").sum())
            rows.append([GN[g], q, len(d), f"{int(d['gt'].sum())} ({full})", viz, *(f"{n[m].n} / {n[m].valid}" for m in "AB")])
            put(f"data.{g}.{q}.vize", viz); put(f"data.{g}.{q}.gt", int(d["gt"].sum())); put(f"data.{g}.{q}.gtfull", full)
            for m in "AB":
                for k in ("n", "valid", "border", "distorted", "na_corr", "na_norm"):
                    put(f"obj.{m}.{g}.{q}.{k}", int(n[m][k]))
    tex("tab_data", "@{}llrrrrr@{}", r"Grup & Sek. & Kare & GT (tam) & Vize & A nesne & B nesne \\", rows, (2, 4))
    for m in "AB":
        q = c[c.method == m]
        for k in ("n", "valid", "border", "distorted", "na_corr", "na_norm"):
            put(f"obj.{m}.all.{k}", int(q[k].sum()))
    t = rd("results/inventory/track_overlap.csv")
    for r in t.itertuples():
        put(f"track.{r.sequence}.{r.block_a}.{r.block_b}", r.shared); put(f"track.{r.sequence}.{r.block_a}.n", r.n_a)
        put(f"track.{r.sequence}.{r.block_a}.{r.block_b}.pct", 100 * r.shared_of_a, 1)
    for q in config.SEQUENCES:
        put(f"mean.{q}", float(s[s.sequence == q]["mean"].mean()), 2)


def unet_values():
    c = config.load()["unet_training"]
    t = pd.read_csv(ROOT / "training.csv")
    b = t[t.epoch == c["best_epoch"]].iloc[0]
    put("unet.epochs", int(len(t))); put("unet.best", int(c["best_epoch"])); put("unet.valdice", float(c["val_dice"]), 4)
    put("unet.seconds", float(c["seconds"]), 0); put("unet.minutes", float(c["seconds"]) / 60, 1); put("unet.torch", c["torch"].replace("_", r"\_"))
    put("unet.gpu", str(c.get("hardware", {}).get("gpu") or c["device"])); put("unet.batch", int(c["batch"]))
    put("unet.peak", float(c.get("hardware", {}).get("peak_memory_mb") or np.nan), 0)
    for k in ("train_loss", "val_loss", "train_dice", "val_dice"):
        put(f"unet.{k}", float(b[k]), 4)
    p = R / "unet" / "colab_timing.csv"
    if p.exists():
        put("unet.gpums", float(pd.read_csv(p).ms.mean()), 1)


# ------------------------------------------------------------------ segmentasyon
def segmentation_tables():
    cfg = config.load()
    A, z = cfg["method_A"], []
    for n, q in (("Vize", A["vize_setting"]), ("Final", A)):
        r, p, v = q["raw"], q["post"], q["val"]
        z.append([n, r["gauss_ksize"] or "yok", r["block_size"], f"{r['c']:.2f}", p["open_radius"], p["min_distance"] or "yok", p["min_area"],
                  num(v["f1"]), num(v["mae"], 2), num(v["bias"], 2), num(v["dice_st"])])
        for k, x in v.items():
            put(f"tune.A.{n}.{k}", float(x), 3 if k.startswith(("f1", "dice")) else 2)
    p, v = cfg["method_B"]["post"], cfg["method_B"]["val"]
    z.append(["B", "--", "--", "--", p["open_radius"] or "yok", p["min_distance"] or "yok", p["min_area"], num(v["f1"]), num(v["mae"], 2), num(v["bias"], 2), num(v["dice_st"])])
    for k, x in v.items():
        put(f"tune.B.{k}", float(x), 3 if k.startswith(("f1", "dice")) else 2)
    for m, q in (("A", A["post"]), ("B", p)):
        for k, x in q.items():
            put(f"post.{m}.{k}", str(x))
    for k, x in A["raw"].items():
        put(f"raw.A.{k}", str(x))
    tex("tab_tuning", "@{}lrrrrrrrrrr@{}", r"Ayar & Gauss & Blok & $c$ & Açma $r$ & WS uz. & Min. alan & Nesne F1 & MAE & Yanlılık & Dice (ST) \\", z)

    s = rd("results/segmentation/summary.csv")
    rows, ext, gt = [], [], []
    for g in ("test", "val", "dev"):
        for q in (*config.SEQUENCES, "toplam"):
            for m in "AB":
                r = s[(s.method == m) & (s.split == g) & (s.sequence == q)].iloc[0]
                for k in s.columns[3:]:
                    x = r[k]
                    put(f"seg.{m}.{g}.{q}.{k}", int(x) if isinstance(x, (int, np.integer)) else float(x),
                        0 if k.startswith("ms") else 2 if k in ("mae", "rmse", "bias") else 3)
                if g == "test":
                    rows.append([m, q, r.n_frames, num(r.dice_st), num(r.iou_st), num(r.precision_st), num(r.recall_st), num(r.mae, 2), num(r.rmse, 2),
                                 num(r.bias, 2), num(r.exact, 2), num(r.object_f1), num(r.ms_total, 0)])
                    gt.append([m, q, r.n_gt_objects, num(r.gt_detected), num(r.gt_object_iou)])
                elif g == "val":
                    ext.append([m, q, r.n_frames, num(r.dice_st), num(r.iou_st), num(r.mae, 2), num(r.rmse, 2), num(r.bias, 2), num(r.exact, 2), num(r.object_f1),
                                r.n_gt_full, num(r.dice_gt)])
    tex("tab_segmentation", "@{}llrrrrrrrrrrr@{}",
        r"Yöntem & Sekans & Kare ($n$) & Dice & IoU & Kesinlik & Duyarlılık & MAE & RMSE & Yanlılık & Tam eşl. & Nesne F1 & ms/kare \\", rows, (2, 4))
    tex("tab_segmentation_val", "@{}llrrrrrrrrrr@{}",
        r"Yöntem & Sekans & Kare ($n$) & Dice & IoU & MAE & RMSE & Yanlılık & Tam eşl. & Nesne F1 & Tam GT ($n$) & Dice (GT) \\", ext, (2, 4))
    tex("tab_gt_objects", "@{}llrrr@{}", r"Yöntem & Sekans & GT çekirdeği & Saptanan & Ort. IoU \\", gt, (2, 4))


# ------------------------------------------------------------------ öznitelikler
DEFS = {
    "int_mean": (r"$\frac{1}{N}\sum_i v_i$", "0--255", "Ortalama floresan parlaklığı"),
    "int_median": (r"$\mathrm{med}(v)$", "0--255", "Uç değerlere dayanıklı parlaklık"),
    "int_std": (r"$\sqrt{\frac{1}{N}\sum_i (v_i-\mu)^2}$", "0--255", "İç parlaklık değişkenliği"),
    "int_min": (r"$\min v$", "0--255", "En karanlık piksel (çekirdekçik, gürültü)"),
    "int_max": (r"$\max v$", "0--255", "En parlak odak"),
    "int_skew": (r"$G_1$, yanlılık düzeltmeli", "birimsiz", "Parlak kuyruğun asimetrisi"),
    "int_kurt": (r"$G_2$, Fisher (normal $=0$)", "birimsiz", "Uç değer ağırlığı"),
    "int_entropy": (r"$-\sum p_k\log_2 p_k$, 256 kutu", "bit", "Gri düzey çeşitliliği"),
    "shp_area": (r"$A$, maske piksel sayısı", r"piksel$^2$", "Çekirdek büyüklüğü"),
    "shp_perimeter": (r"$P$, regionprops kestirimi", "piksel", "Sınır uzunluğu"),
    "shp_circularity": (r"$4\pi A/P^2$", "birimsiz", "Daireye yakınlık, sınır pürüzü"),
    "shp_eccentricity": (r"$\sqrt{1-b^2/a^2}$", "0--1", "Uzama derecesi"),
    "shp_solidity": (r"$A/A_{\mathrm{dışbükey}}$", "0--1", "Girinti, birleşik nesne belirtisi"),
    "shp_major": (r"$a$, eşdeğer elips büyük ekseni", "piksel", "En uzun yöndeki boy"),
    "shp_minor": (r"$b$, eşdeğer elips küçük ekseni", "piksel", "En kısa yöndeki en"),
    "shp_axis_ratio": (r"$a/b$", "birimsiz", "Uzunluk/en oranı"),
    "tex_contrast": (r"$\sum p_{ij}(i-j)^2$", r"düzey$^2$", "Komşu piksel farkı (karesel)"),
    "tex_dissimilarity": (r"$\sum p_{ij}|i-j|$", "düzey", "Komşu piksel farkı (doğrusal)"),
    "tex_homogeneity": (r"$\sum p_{ij}/(1+(i-j)^2)$", "0--1", "Yerel düzgünlük"),
    "tex_energy": (r"$\sqrt{\sum p_{ij}^2}$", "0--1", "Doku tekdüzeliği"),
    "tex_asm": (r"$\sum p_{ij}^2$", "0--1", "Açısal ikinci moment"),
    "tex_correlation": (r"$\sum p_{ij}(i-\mu)(j-\mu)/\sigma^2$", "$-1$--1", "Komşu gri düzeylerin doğrusal ilişkisi"),
    "tex_entropy": (r"$-\sum p_{ij}\log_2 p_{ij}$", "bit", "Doku karmaşıklığı"),
    "tex_max_prob": (r"$\max p_{ij}$", "0--1", "En sık komşuluk çiftinin payı"),
}


def feature_tables():
    tex("tab_definitions", "@{}rllll@{}", r"No. & Öznitelik & Tanım & Birim & Görüntüde temsil ettiği \\",
        [[i + 1, F.NAMES[f], *DEFS[f]] for i, f in enumerate(F.FEATURES)], (8, 16))
    s = rd("selection.csv")
    c = s[s.unit == "çekirdek"].set_index(["method", "feature"])
    rows = []
    for f in F.FEATURES:
        r = [F.NAMES[f]]
        for m in "AB":
            q = c.loc[(m, f)]
            mark = r"$^{" + str(int(q.order)) + "}$" if q.order <= 10 else ""
            r += [f"{sig(q.mean0)} $\\pm$ {sig(q.std0)}", f"{sig(q.mean1)} $\\pm$ {sig(q.std1)}", num(q.fisher), num(q.cohen_d, 2), f"{int(q.fisher_rank)}{mark}" if np.isfinite(q.fisher_rank) else "sabit"]
            put(f"feat.{m}.{f}.fisher", float(q.fisher)); put(f"feat.{m}.{f}.d", float(q.cohen_d), 2); put(f"feat.{m}.{f}.rank", int(q.fisher_rank) if np.isfinite(q.fisher_rank) else "NA")
            put(f"feat.{m}.{f}.m0", sig(q.mean0)); put(f"feat.{m}.{f}.m1", sig(q.mean1))
        rows.append(r)
    tex("tab_separation", "@{}l" + "rrrrr" * 2 + "@{}",
        [r" & \multicolumn{5}{c}{A (klasik)} & \multicolumn{5}{c}{B (U-Net)} \\ \cmidrule(lr){2-6}\cmidrule(l){7-11}",
         r"Öznitelik & 01 ort. $\pm$ ss & 02 ort. $\pm$ ss & Fisher & Cohen $d$ & Sıra & 01 ort. $\pm$ ss & 02 ort. $\pm$ ss & Fisher & Cohen $d$ & Sıra \\"], rows, (8, 16))
    rows = []
    for u, key in (("çekirdek", "cell"), ("kare", "frame")):
        for k in range(10):
            r = [u.capitalize() if k == 0 else "", k + 1]
            for m in "AB":
                q = s[(s.method == m) & (s.unit == u) & (s.order == k + 1)]
                if q.empty:
                    r += ["--", "--"]; continue
                q = q.iloc[0]
                put(f"sel.{key}.{m}.{k + 1}", F.pretty(q.feature))
                r += [F.pretty(q.feature) + (r"$^{\dagger}$" if q.deferred else ""), num(q.fisher)]
            rows.append(r)
    tex("tab_selected", "@{}lrlrlr@{}", r"Birim & Sıra & A & Fisher & B & Fisher \\", rows, (10,))
    for u, key in (("çekirdek", "cell"), ("kare", "frame")):
        t = {m: set(s[(s.method == m) & (s.unit == u) & (s.order <= 10)].feature) for m in "AB"}
        put(f"sel.{key}.common", len(t["A"] & t["B"]))
        for k in (3, 5):
            put(f"sel.{key}.common{k}", len(set(s[(s.method == "A") & (s.unit == u) & (s.order <= k)].feature) & set(s[(s.method == "B") & (s.unit == u) & (s.order <= k)].feature)))
        for m in "AB":
            q = s[(s.method == m) & (s.unit == u)]
            put(f"sel.{key}.{m}.deferred", int(q.deferred.sum())); put(f"sel.{key}.{m}.bad", int((q.status != "ok").sum())); put(f"sel.{key}.{m}.readded", int(q[q.order <= 10].deferred.sum()))
    g = pd.read_csv(R / "features" / "glcm_experiment.csv")
    tex("tab_glcm", "@{}lrrrrrrrr@{}", r"Yön. & $L$ & $d$ & Kontrast 01 & Kontrast 02 & Homoj. 01 & Homoj. 02 & Fisher (K/H) & Kull. $n$ \\",
        [[r.method, r.levels, r.distance, num(r.contrast_01), num(r.contrast_02), num(r.homogeneity_01), num(r.homogeneity_02),
          f"{r.contrast_fisher:.2f} / {r.homogeneity_fisher:.2f}", f"{r.usable}/{r.n}"] for r in g.itertuples()], (4,))
    for r in g.itertuples():
        for k in ("contrast_fisher", "homogeneity_fisher", "usable", "n", "contrast_01", "contrast_02"):
            put(f"glcm.{r.method}.{r.levels}.{r.distance}.{k}", getattr(r, k))


# ------------------------------------------------------------------ sınıflandırma
def classification_tables():
    d = pd.read_csv(ROOT / "metrics.csv").set_index(["method", "experiment", "split"])
    for (m, e, g), r in d.iterrows():
        for k, n in (("accuracy", "acc"), ("balanced_accuracy", "ba"), ("precision", "pre"), ("recall", "rec"), ("f1", "f1"), ("coverage", "cov")):
            put(f"{m}.{e}.{g}.{n}", float(r[k]))
        for k in ("n0", "n1", "c00", "c01", "c10", "c11", "c0_none", "c1_none"):
            put(f"{m}.{e}.{g}.{k}", int(r[k]))
        put(f"{m}.{e}.{g}.r0", float(r.c00 / r.n0)); put(f"{m}.{e}.dim", str(r["dim"]))
    rows = []
    for e in EX:
        r = [e, "Kare" if d.loc[("A", e, "test")].unit == "kare" else "Çekirdek", d.loc[("A", e, "test")]["dim"]]
        for m in "AB":
            v, t = d.loc[(m, e, "val")], d.loc[(m, e, "test")]
            if str(d.loc[('A', e, 'test')]['dim']) != str(d.loc[('B', e, 'test')]['dim']) or e == "D12":
                r[2] = f"{d.loc[('A', e, 'test')]['dim']} / {d.loc[('B', e, 'test')]['dim']}"
            r += [num(v.balanced_accuracy), num(v.f1), f"{t.n0} / {t.n1}", num(t.accuracy), num(t.balanced_accuracy), num(t.f1)]
        rows.append(r)
    tex("tab_experiments", "@{}llr" + "rrrrrr" * 2 + "@{}",
        [r" & & & \multicolumn{6}{c}{A (klasik)} & \multicolumn{6}{c}{B (U-Net)} \\ \cmidrule(lr){4-9}\cmidrule(l){10-15}",
         r" & & & \multicolumn{2}{c}{Doğrulama} & \multicolumn{4}{c}{Test} & \multicolumn{2}{c}{Doğrulama} & \multicolumn{4}{c}{Test} \\ \cmidrule(lr){4-5}\cmidrule(lr){6-9}\cmidrule(lr){10-11}\cmidrule(l){12-15}",
         r"Deney & Birim & Boyut & DD & F1 & $n_0/n_1$ & Doğ. & DD & F1 & DD & F1 & $n_0/n_1$ & Doğ. & DD & F1 \\"], rows)
    rows = []
    for m in "AB":
        for g in ("val", "test"):
            a = {e: d.loc[(m, e, g)] for e in ("D06", "D07", "D15")}
            x, y = (100 * (a[e].balanced_accuracy - a["D06"].balanced_accuracy) for e in ("D15", "D07"))
            put(f"{m}.{g}.d15d06", f"{x:+.1f}".replace("-", "$-$")); put(f"{m}.{g}.d07d06", f"{y:+.1f}".replace("-", "$-$"))
            rows.append([m, GN[g], *(num(a[e].balanced_accuracy) for e in a), *(num(a[e].f1) for e in a), V[f"{m}.{g}.d15d06"], V[f"{m}.{g}.d07d06"]])
    tex("tab_d15", "@{}llrrrrrrrr@{}",
        [r" & & \multicolumn{3}{c}{Dengeli doğruluk} & \multicolumn{3}{c}{F1} & \multicolumn{2}{c}{Fark (yüzde puan)} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-10}",
         r"Yöntem & Grup & D06 & D07 & D15 & D06 & D07 & D15 & D15$-$D06 & D07$-$D06 \\"], rows, (2,))
    s = pd.read_csv(R / "classification" / "d12_selection.csv")
    tex("tab_d12", "@{}llrrrl@{}", r"Yöntem & Kaynak & Boyut & Doğr. DD & Doğr. F1 & Seçim \\",
        [[r.method, r.source, r.dim, num(r.val_balanced_accuracy), num(r.val_f1), "seçildi" if r.selected else ""] for r in s.itertuples()], (3,))
    for r in s[s.selected == 1].itertuples():
        put(f"d12.{r.method}", r.source); put(f"d12.{r.method}.dim", int(r.dim))
    cl = config.load()["classification"]["D11"]
    for m in "AB":
        put(f"d11.{m}.feature", F.NAMES[cl[m]["feature"]]); put(f"d11.{m}.thr", sig(cl[m]["threshold"])); put(f"d11.{m}.high", "0" + str(cl[m]["high_class"] + 1))
    import json
    v = json.loads((R / "classification" / "vote_example.json").read_text(encoding="utf-8"))
    put("vote.id", f"{v['method']}-D16, {v['sequence']}/t{int(v['frame']):03d}"); put("vote.n0", int(v["n0"])); put("vote.n1", int(v["n1"]))
    put("vote.d0", float(v["mean_d0"]), 2); put("vote.d1", float(v["mean_d1"]), 2); put("vote.pred", f"0{int(float(v['pred_class'])) + 1}"); put("vote.reason", v["reason"])
    p = rd("predictions.csv")
    q = p[(p.method == v["method"]) & (p.experiment == "D12") & (p.sequence == v["sequence"]) & (p.frame == int(v["frame"]))].iloc[0]
    put("vote.d12n0", int(q.n0)); put("vote.d12n1", int(q.n1)); put("vote.d12pred", f"0{int(float(q.pred_class)) + 1}")
    for m in "AB":
        for e in ("D12", "D16"):
            z = p[(p.method == m) & (p.experiment == e) & (p.split == "test")]
            put(f"{m}.{e}.ties", int((z.n0 == z.n1).sum()))


# ------------------------------------------------------------------ kontroller ve bonus
def control_tables():
    d = pd.read_csv(R / "controls" / "preprocessing.csv").set_index(["method", "version", "split"])
    rows = []
    for m in "AB":
        for g in ("val", "test"):
            q = {v: d.loc[(m, v, g)] for v in ("raw", "minmax", "clahe")}
            rows.append([m, GN[g], int(q["raw"].n0 + q["raw"].n1), *(num(q[v].balanced_accuracy) for v in q), *(num(q[v].f1) for v in q)])
            for v in q:
                put(f"prep.{m}.{v}.{g}.ba", float(q[v].balanced_accuracy)); put(f"prep.{m}.{v}.{g}.f1", float(q[v].f1))
    tex("tab_preprocessing", "@{}llrrrrrrr@{}", [r" & & & \multicolumn{3}{c}{Dengeli doğruluk} & \multicolumn{3}{c}{F1} \\ \cmidrule(lr){4-6}\cmidrule(l){7-9}",
                                                 r"Yön. & Grup & $n$ & Ham & Min--maks & CLAHE & Ham & Min--maks & CLAHE \\"], rows, (2,))
    b = pd.read_csv(R / "controls" / "boundary_summary.csv")
    rows = []
    for f in b.feature.unique():
        r = [F.NAMES[f]]
        for sc in ("test", "tümü"):
            q = b[(b.scope == sc) & (b.feature == f)].set_index("method")
            r += ([sig(q.loc["A"].gt_mean)] if sc == "tümü" else []) + [sig(q.loc[m].mean_abs) for m in "AB"]
            for m in "AB":
                k = "all" if sc == "tümü" else "test"
                put(f"bnd.{k}.{m}.{f}.abs", sig(q.loc[m].mean_abs)); put(f"bnd.{k}.{m}.{f}.rel", 100 * float(q.loc[m].median_rel), 1); put(f"bnd.{k}.{m}.{f}.bias", sig(q.loc[m].bias))
                put(f"bnd.{k}.n", int(q.loc[m].n)); put(f"bnd.{k}.{m}.iou", float(q.loc[m].mean_iou))
        rows.append(r)
    tex("tab_boundary", "@{}lrrrrr@{}", [rf" & \multicolumn{{2}}{{c}}{{Test ($n={V['bnd.test.n']}$)}} & \multicolumn{{3}}{{c}}{{Tüm GT kareleri ($n={V['bnd.all.n']}$)}} \\ \cmidrule(lr){{2-3}}\cmidrule(l){{4-6}}",
                                         r"Ölçü & A & B & GT ort. & A & B \\"], rows)
    n = rd("results/controls/boundary_counts.csv")
    for k in ("gt", "matched_A", "matched_B", "matched_both"):
        put(f"bnd.count.{k}", int(n[k].sum())); put(f"bnd.count.test.{k}", int(n[n.split == "test"][k].sum()))
    v = pd.read_csv(R / "controls" / "visual_guess_summary.csv").set_index("source")
    for k, s in (("human", "İnsan"), ("A", "A-D12"), ("B", "B-D12")):
        put(f"vis.{k}.acc", float(v.loc[s].accuracy), 2); put(f"vis.{k}.right", int(round(v.loc[s].accuracy * v.loc[s].n)))
    e = pd.read_csv(R / "controls" / "error_objects.csv")
    for m in "AB":
        for k, s in (("merge", "birleşme"), ("split", "parçalanma"), ("extra", "fazladan"), ("miss", "kaçırma")):
            put(f"err.{m}.{k}", int(((e.method == m) & (e.kind == s)).sum()))


def bonus_tables():
    a = pd.read_csv(R / "bonus" / "b1_reference_masks.csv")
    tex("tab_b1", "@{}lrrrrrr@{}", r"Maske & Gel. $n_0/n_1$ & Test $n_0/n_1$ & Test kare & DD & F1 & Boyut \\",
        [[{"GT": "Referans (GT)"}.get(r.mask, r.mask), f"{r.dev_nuclei_01} / {r.dev_nuclei_02}", f"{r.test_nuclei_01} / {r.test_nuclei_02}", f"{r.test_frames_01} / {r.test_frames_02}",
          num(r.balanced_accuracy), num(r.f1), r.dim] for r in a.itertuples()])
    for r in a.itertuples():
        for k in ("balanced_accuracy", "f1", "dev_nuclei_01", "dev_nuclei_02", "test_nuclei_01", "test_nuclei_02", "dev_frames_01", "dev_frames_02", "test_frames_01", "test_frames_02"):
            put(f"b1.{r.mask}.{k}", getattr(r, k))
    b, c = pd.read_csv(R / "bonus" / "b2_common_nuclei.csv"), pd.read_csv(R / "bonus" / "b2_agreement.csv").iloc[0]
    tex("tab_b2", "@{}llrrr@{}", r"Deney & Alt küme & $n_0/n_1$ & DD & F1 \\", [[f"{r.method}-D07", r.subset, f"{r.n0} / {r.n1}", num(r.balanced_accuracy), num(r.f1)] for r in b.itertuples()], (2,))
    for k in c.index:
        put(f"b2.{k}", int(c[k]))
    for r in b.itertuples():
        put(f"b2.{r.method}.{'all' if r.subset.startswith('tüm') else 'common'}.ba", r.balanced_accuracy)
    b = pd.read_csv(R / "bonus" / "b3_background.csv")
    t = b.pivot_table(index=["input", "dim"], columns="split", values=["balanced_accuracy", "f1"], sort=False).reset_index()
    tex("tab_b3", "@{}lrrrr@{}", r"Kare girdisi & Boyut & Doğr. DD & Test DD & Test F1 \\",
        [[r[("input", "")], r[("dim", "")], num(r[("balanced_accuracy", "val")]), num(r[("balanced_accuracy", "test")]), num(r[("f1", "test")])] for _, r in t.iterrows()])
    for r in b.itertuples():
        k = {"Tam": "full", "Ark": "bg", "Çek": "nuc", "A-D": "D13A", "B-D": "D13B"}[r.input[:3]] + (r.input[-2] if r.input.startswith("Çek") else "")
        put(f"b3.{k}.{r.split}.ba", r.balanced_accuracy); put(f"b3.{k}.dim", int(r.dim))
    q = pd.read_csv(R / "bonus" / "b4_repeated_tracks.csv")
    tex("tab_b4", "@{}llrrrrr@{}", r"Deney & Alt küme & $n_0/n_1$ & İz & DD & F1 & Eşleşmeyen \\",
        [[f"{r.method}-D07", r.subset, f"{r.n0} / {r.n1}", r.unique_tracks, num(r.balanced_accuracy), num(r.f1), f"{r.unmatched_markers}/{r.tra_markers}"] for r in q.itertuples()], (2,))
    for r in q.itertuples():
        k = "all" if "tüm" in r.subset else "new"
        put(f"b4.{r.method}.{k}.ba", r.balanced_accuracy); put(f"b4.{r.method}.{k}.n0", r.n0); put(f"b4.{r.method}.{k}.n1", r.n1); put(f"b4.{r.method}.unmatched", r.unmatched_markers); put("b4.markers", r.tra_markers)
        put(f"b4.{r.method}.{k}.recall1", float(r.recall)); put(f"b4.{r.method}.{k}.acc", r.accuracy)
    for r in rd("results/bonus/b4_tracks.csv").itertuples():
        put(f"b4.{r.sequence}.pct", r.percent, 1); put(f"b4.{r.sequence}.n", int(r.test_tracks)); put(f"b4.{r.sequence}.seen", int(r.seen_in_dev))


def log_excerpts():
    """Koşu günlüklerinden kısa kesitler (rapor eki). İçerik değiştirilmez; yalnız tarih kısaltılır, uzun satır kesilir."""
    for name, step, keep in (("log_lock", "s07_predict_lock", 48), ("log_eval", "s08_evaluate", 0)):
        run = sorted((ROOT / "logs" / "runs").glob(f"*_{step}"))[-1]
        lines = (run / "run.log").read_text(encoding="utf-8").splitlines()
        if step == "s07_predict_lock":
            lines = lines[:12] + ["..."] + lines[-2:]
        if step == "s08_evaluate":
            i = next(k for k, s in enumerate(lines) if "Dengeli doğruluk:" in s)
            lines = lines[:2] + ["..."] + lines[i:i + 20] + ["..."] + lines[-1:]
        (G / f"{name}.txt").write_text("\n".join(f"$ python scripts/{step}.py" if k < 0 else s[11:108] if s[:2] == "20" else s[:97]
                                                 for k, s in enumerate(["", *lines[:keep or None]], -1)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    with RunLogger("s11_tables") as run:
        G.mkdir(parents=True, exist_ok=True)
        for fn in (data_tables, unet_values, segmentation_tables, feature_tables, classification_tables, control_tables, bonus_tables, log_excerpts):
            fn()
        c1 = lock.lock_commit()
        put("commit.one", c1[:10])
        c2 = lock.git("log", "--reverse", "--format=%H", "--", "metrics.csv").splitlines()
        put("commit.two", c2[0][:10] if c2 else "bekliyor")
        put("repo", "https://github.com/capvildan/Goruntu_Isleme_Odev_2")
        (G / "values.tex").write_text("% s11_tables.py üretir; elle değiştirmeyin\n" + "".join(
            f"\\expandafter\\def\\csname v@{k}\\endcsname{{{v}}}\n" for k, v in ((k, re.sub(r"^-(?=\d)", "$-$", v)) for k, v in V.items())), encoding="utf-8")
        run.info(f"{len(V)} değer, {len(list(G.glob('tab_*.tex')))} tablo yazıldı; commit'ler {V['commit.one']} → {V['commit.two']}")
        run.event("tables", values=len(V))
