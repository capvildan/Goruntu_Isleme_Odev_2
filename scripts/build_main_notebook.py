"""main.ipynb üretici: klasik yöntem, analiz ve otomatik 32 deney döngüsü tek defterde.

Defter veri görüntüsü ÇIKTILAMAZ (yönerge s.12); yalnız tablo ve veri içermeyen grafik üretir. Kayıtlı sonuçların üzerine
yazmaz: her aşamayı baştan hesaplar ve teslim edilen CSV'lerle karşılaştırır.
"""
import _bootstrap  # noqa: F401
import nbformat as nbf
from nucseq import config

C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Hücre çekirdeklerinden görüntü sekansını belirleme
**Vildan ÇAP · 264329001 · seed 31027**

Bu defter, teslim edilen tahminleri ve ölçütleri ham karelerden başlayarak **yeniden üretir** ve kayıtlı CSV'lerle karşılaştırır.
Derin öğrenme yalnız B yönteminin segmentasyonundadır; eğitim `UNet_Starter.ipynb` içindedir.

| Bölüm | İçerik | Yönerge |
|---|---|---|
| 1 | Veri, bölünme, seed | s.2 |
| 2 | A ve B maskeleri, son işlem | s.3–4 |
| 3 | 24 öznitelik ve seçim | s.5–7 |
| 4 | Otomatik deney döngüsü (A/B × D01–D16) | s.8, 18, 19 |
| 5 | Ölçütler ve kayıtlı sonuçla karşılaştırma | s.9 |
| 6 | Kontroller ve bonuslar | s.9–10 |

Tam üretim sırası (`scripts/s00 … s11`) `README.txt` dosyasındadır. Veri klasörü `config.json` ya da `CELL_DATA_ROOT` ile verilir.
""")
code("""
import sys, json, subprocess
from pathlib import Path
ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import numpy as np, pandas as pd
from IPython.display import display
from nucseq import config, features as F, io, model, segment, unet
cfg = config.load()
np.random.seed(config.SEED)
rd = lambda p: pd.read_csv(ROOT / p, dtype={"sequence": str})
print("seed:", config.SEED, "| veri klasörü bulundu:", config.data_root().is_dir())
""")
md("## 1. Veri ve zaman blokları")
code("""
split = rd("split.csv")
display(split.groupby(["split", "sequence"]).agg(kare=("frame", "size"), ilk=("frame", "min"), son=("frame", "max"), GT_SEG=("gt", "sum")))
display(rd("results/inventory/track_overlap.csv"))
""")
md("""
## 2. İki segmentasyon yöntemi
A: histogram eşitleme → Gauss → uyarlamalı eşik. B: eğitilmiş U-Net (`best_model.pth`). Son işlem fonksiyonu ortaktır.
Aşağıda her gruptan ve sekanstan birer kare baştan işlenir, nesne sayısı ve alanları `cells.csv` ile karşılaştırılır.
""")
code("""
print("A:", cfg["method_A"]["raw"], cfg["method_A"]["post"])
print("B:", cfg["method_B"]["post"])
rg = cfg["intensity_range"]
net = unet.load(ROOT / "best_model.pth")
cells = rd("cells.csv")

def segment_frame(method, img):
    raw = segment.raw_mask_a(img, cfg["method_A"]["raw"]) if method == "A" else unet.predict(net, img, rg["lo"], rg["hi"])
    return segment.postprocess(raw, cfg[f"method_{method}"]["post"])

rows = []
for s, f in [("01", 5), ("02", 5), ("01", 30), ("02", 30), ("01", 60), ("02", 60)]:
    img = np.array(io.read_image(s, f))
    for m in "AB":
        x = pd.DataFrame(F.object_features(img, segment_frame(m, img), rg["lo"], rg["hi"]))
        k = cells[(cells.method == m) & (cells.sequence == s) & (cells.frame == f)]
        rows.append(dict(yontem=m, sekans=s, kare=f, nesne=len(x), kayitli=len(k),
                         alan_en_buyuk_fark=float(np.abs(x.shp_area.values - k.shp_area.values).max()) if len(x) == len(k) else np.nan))
display(pd.DataFrame(rows))
""")
md("## 3. Öznitelik seçimi (yalnız geliştirme)")
code("""
valid, frames = cells[cells.valid == 1], rd("frames.csv")
sel = {}
for m in "AB":
    sel[m, "cell"] = model.rank_features(valid[(valid.method == m) & (valid.split == "dev")], F.FEATURES)
    sel[m, "frame"] = model.rank_features(frames[(frames.method == m) & (frames.split == "dev") & (frames.n_valid > 0)], F.frame_columns())
    print(m, "ilk 10 çekirdek özniteliği:", model.top(sel[m, "cell"], 10))
display(sel["B", "cell"].sort_values("order")[["feature", "mean0", "std0", "mean1", "std1", "fisher", "cohen_d", "order", "deferred", "correlated_with"]].head(10))
""")
md("""
## 4. Otomatik deney döngüsü: A ve B için D01–D16
Merkezler, ölçek ve eşik geliştirmeden gelir. D12 kaynağı yalnız doğrulamada seçilir.
""")
code("""
from s07_predict_and_lock import cell_experiments, cell_rows, vote_rows, frame_rows

out = []
for m in "AB":
    q = valid[valid.method == m]
    dev, ev = q[q.split == "dev"], q[q.split.isin(["val", "test"])]
    models = cell_experiments(dev, sel[m, "cell"])
    cp = {k: cell_rows(k, v, ev, m) for k, v in models.items()}
    cand = []
    for k in ("D08", "D09", "D10"):
        v = vote_rows("D12", cp[k], m, models[k].dim); w = v[v.split == "val"]
        cand.append((round(model.class_metrics(w.true_class, w.pred_class)["balanced_accuracy"], 12), -models[k].dim, k, v))
    ba, _, src, v12 = max(cand, key=lambda t: t[:2])
    print(f"{m}-D12 kaynağı: {src} (doğrulama dengeli doğruluk {ba:.3f}); kayıtlı: {cfg['classification']['D12_source'][m]}")
    fr = frames[frames.method == m]; fd, fe = fr[(fr.split == "dev") & (fr.n_valid > 0)], fr[fr.split.isin(["val", "test"])]
    d13 = model.NearestCentroid.fit(fd, F.frame_columns())
    d14 = model.NearestCentroid.fit(fd, model.top(sel[m, "frame"], 10))
    out += [*cp.values(), v12, frame_rows("D13", d13, fe, m), frame_rows("D14", d14, fe, m), vote_rows("D16", cp["D15"], m, "D15")]
pred = pd.concat(out, ignore_index=True)
key = ["method", "experiment", "split", "sample_id"]
z = pred[key + ["pred_class"]].merge(rd("predictions.csv")[key + ["pred_class"]], on=key, how="outer", suffixes=("", "_kayit"))
fark = int((pd.to_numeric(z.pred_class).fillna(-1) != pd.to_numeric(z.pred_class_kayit).fillna(-1)).sum())
print(f"{len(z)} tahmin, kayıtlı predictions.csv ile farklı olan: {fark}")
assert fark == 0
""")
md("## 5. Ölçütler\nSınıf 1 (sekans 02) pozitiftir. \"Karar yok\" kareleri doğrulukta hata sayılır.")
code("""
met = pd.DataFrame([dict(method=a, experiment=e, split=g, **model.class_metrics(q.true_class, q.pred_class))
                    for (a, e, g), q in pred.groupby(["method", "experiment", "split"])])
saved = rd("metrics.csv").set_index(["method", "experiment", "split"])
k = met.set_index(["method", "experiment", "split"])
print("metrics.csv ile en büyük fark:", float(np.nanmax(np.abs(k.balanced_accuracy - saved.balanced_accuracy.reindex(k.index)))))
display(met.pivot_table(index="experiment", columns=["split", "method"], values="balanced_accuracy").round(3))
display(met.pivot_table(index="experiment", columns=["split", "method"], values="f1").round(3))
""")
code("""
import matplotlib.pyplot as plt
from nucseq import viz
viz.style()
t = met[met.split == "test"].pivot(index="experiment", columns="method", values="balanced_accuracy")
fig, ax = plt.subplots(figsize=(7.2, 2.6))
for i, m in enumerate("AB"):
    ax.bar(np.arange(16) + (i - .5) * .38, t[m], .36, color=viz.METHOD[m], label=viz.METHOD_NAME[m])
ax.axhline(.5, color="#888", lw=.8, ls="--"); ax.set_xticks(range(16), t.index); ax.set_ylabel("Dengeli doğruluk (test)")
ax.set_ylim(0, 1.05); ax.legend(ncol=2, loc="lower right"); plt.show()
""")
md("## 6. Segmentasyon, kontroller ve bonuslar\nTest referansları kilit doğrulandıktan sonra `scripts/s08_evaluate.py` ile okunmuştur; burada kayıtlı sonuçlar gösterilir.")
code("""
s = rd("results/segmentation/summary.csv")
display(s[s.split == "test"][["method", "sequence", "n_frames", "dice_st", "iou_st", "precision_st", "recall_st", "mae", "rmse", "bias", "exact", "object_f1", "ms_total"]].round(3))
for p in ("controls/visual_guess_summary", "controls/preprocessing", "controls/boundary_summary", "bonus/b1_reference_masks",
          "bonus/b2_common_nuclei", "bonus/b2_agreement", "bonus/b3_background", "bonus/b4_tracks", "bonus/b4_repeated_tracks"):
    print(p); display(pd.read_csv(ROOT / "results" / f"{p}.csv").round(3))
""")

if __name__ == "__main__":
    nb = nbf.v4.new_notebook(cells=C, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")))
    for i, c in enumerate(nb.cells):
        c["id"] = f"h{i:02d}"
    nbf.validate(nb)
    nbf.write(nb, config.ROOT / "main.ipynb")
    print("main.ipynb yazıldı:", len(C), "hücre")
