"""F9: veri görüntüsü içeren şekiller (figures/private, git dışı). Kilit doğrulandıktan sonra çalışır."""
import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from nucseq import config, features as F, io, lock, segment, viz
from nucseq.runlog import RunLogger
from skimage.segmentation import find_boundaries

from s08_evaluate import raw_mask

plt = viz.plt
WIN = tuple(config.CFG["visual_guess"]["display_window"])
RED, YEL = "#ff5a5a", "#ffd400"


def rgb(img, win=WIN):
    x = np.clip((img.astype(float) - win[0]) / (win[1] - win[0]), 0, 1)
    return np.repeat(x[..., None], 3, 2)


def paint(img, lab, color, win=WIN, thick=1):
    out = rgb(img, win)
    b = find_boundaries(lab, mode="inner" if thick == 1 else "thick")
    out[b] = plt.matplotlib.colors.to_rgb(color)
    return out


def show(ax, a, title=""):
    ax.imshow(a, cmap="gray", interpolation="nearest"); ax.set_title(title, fontsize=7); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def masks_compare(cfg, seg):
    """R-27: ham, referans ve iki yöntemin son işlem öncesi/sonrası maskeleri; aynı ölçek, tam kare."""
    fig, axes = plt.subplots(2, 6, figsize=(viz.TWOCOL, 2.75))
    chosen = {}
    for i, s in enumerate(config.SEQUENCES):
        q = seg[(seg.split == "test") & (seg.sequence == s)].groupby("frame").dice_st.mean()
        f = int((q - q.median()).abs().idxmin())      # medyan başarılı kare (seçmece değil)
        chosen[s] = f
        panels = [rgb(io.read_image(s, f)), io.read_label(s, f, "ST") > 0, raw_mask("A", s, f, cfg), io.read_objects("A", s, f) > 0,
                  raw_mask("B", s, f, cfg), io.read_objects("B", s, f) > 0]
        for ax, p, t in zip(axes[i], panels, (f"Ham, {s}/t{f:03d}", "Referans (ST)", "A, önce", "A, sonra", "B, önce", "B, sonra")):
            show(ax, p, t)
    fig.tight_layout(w_pad=.3, h_pad=1.6)
    viz.save(fig, config.PRIVATE, "masks_compare")
    return chosen


def overlays(chosen):
    fig, axes = plt.subplots(2, 3, figsize=(viz.TWOCOL, 5.0))
    for i, (s, f) in enumerate(chosen.items()):
        img = io.read_image(s, f)
        show(axes[i, 0], paint(img, io.read_label(s, f, "ST"), "#ffffff", thick=2), f"{s}/t{f:03d}: ST referansı")
        for j, m in enumerate("AB"):
            lab = io.read_objects(m, s, f)
            show(axes[i, j + 1], paint(img, lab, viz.METHOD[m], thick=2), f"{viz.METHOD_NAME[m]}: {lab.max()} nesne")
            tra = io.read_label(s, f, "TRA")
            for t in np.unique(tra[tra > 0]):
                r, c = np.nonzero(tra == t)
                axes[i, j + 1].plot(c.mean(), r.mean(), "+", color=YEL, ms=4, mew=.8)
    fig.tight_layout(w_pad=.3, h_pad=1.6)
    viz.save(fig, config.PRIVATE, "overlays")


def cleaning(cfg, chosen):
    """Son işlemin bir çekirdek kümesindeki etkisi."""
    s, f = "02", chosen["02"]
    img = io.read_image(s, f)
    sl = np.s_[60:420, 180:740]
    fig, axes = plt.subplots(2, 3, figsize=(viz.TWOCOL, 3.35))
    for i, m in enumerate("AB"):
        raw, lab = raw_mask(m, s, f, cfg), io.read_objects(m, s, f)
        show(axes[i, 0], raw[sl], f"{m}: ham maske"); show(axes[i, 1], lab[sl] > 0, f"{m}: temizlenmiş maske")
        show(axes[i, 2], paint(img, lab, viz.METHOD[m])[sl], f"{m}: ayrılmış nesneler")
    fig.tight_layout(w_pad=.3, h_pad=1.6)
    viz.save(fig, config.PRIVATE, "cleaning")


def crop(r, pad=26):
    cy, cx = (r.r0 + r.r1) // 2, (r.c0 + r.c1) // 2
    h = max(r.r1 - r.r0, r.c1 - r.c0) // 2 + pad
    y, x = int(np.clip(cy - h, 0, max(0, 1024 - 2 * h))), int(np.clip(cx - h, 0, max(0, 1024 - 2 * h)))
    return np.s_[y:y + 2 * h, x:x + 2 * h]


def error_gallery(run):
    """Her yöntem ve hata türü için alanı medyana en yakın örnek; yanlış sınıflanan D15 çekirdeği ayrıca."""
    e = pd.read_csv(config.RESULTS / "controls" / "error_objects.csv", dtype={"sequence": str})
    p = pd.read_csv(config.ROOT / "predictions.csv", dtype={"sequence": str})
    cells = pd.read_csv(config.ROOT / "cells.csv", dtype={"sequence": str}).set_index(["method", "sequence", "frame", "object_id"])
    kinds = ["birleşme", "parçalanma", "fazladan", "kaçırma", "yanlış sınıf (D15)"]
    fig, axes = plt.subplots(2, 5, figsize=(viz.TWOCOL, 3.15))
    log = []
    for i, m in enumerate("AB"):
        for j, k in enumerate(kinds):
            ax = axes[i, j]
            if j < 4:
                q = e[(e.method == m) & (e.kind == k)]
                if q.empty:
                    ax.text(.5, .5, "gözlenmedi", ha="center", va="center", fontsize=7.5, color=viz.MUTED, transform=ax.transAxes)
                    show(ax, np.ones((2, 2, 3)), f"{m}: {k} (n=0)"); log.append(dict(method=m, kind=k, n=0)); continue
                r = q.loc[(q.area - q.area.median()).abs().idxmin()]
            else:
                q = p[(p.method == m) & (p.experiment == "D15") & (p.split == "test")]
                q = q[pd.to_numeric(q.pred_class) != q.true_class]
                if q.empty:
                    show(ax, np.ones((2, 2, 3)), f"{m}: {k} (n=0)"); continue
                w = q.loc[(q.d0 - q.d1).abs().idxmax()]          # en "emin" yanlış
                c = cells.loc[(m, w.sequence, int(w.frame), int(w.object_id))]
                r = pd.Series(dict(sequence=w.sequence, frame=int(w.frame), ident=int(w.object_id), area=c.shp_area, r0=int(c.bbox_r0),
                                   c0=int(c.bbox_c0), r1=int(c.bbox_r1), c1=int(c.bbox_c1)))
            sl, img = crop(r), io.read_image(r.sequence, int(r.frame))
            win = (0, max(20, float(np.percentile(img[sl], 99.5))))
            lab, tra = io.read_objects(m, r.sequence, int(r.frame)), io.read_label(r.sequence, int(r.frame), "TRA")
            show(ax, paint(img, lab, viz.METHOD[m], win)[sl], f"{m}: {k} (n={len(q)})\n{r.sequence}/t{int(r.frame):03d}")
            t = tra[sl]
            for v in np.unique(t[t > 0]):
                y, x = np.nonzero(t == v); ax.plot(x.mean(), y.mean(), "+", color=YEL, ms=6, mew=1.1)
            log.append(dict(method=m, kind=k, n=len(q), sequence=r.sequence, frame=int(r.frame), ident=int(r.ident), area=float(r.area)))
    fig.legend(handles=[Line2D([], [], color=viz.METHOD[m], label=f"{m} sınırı") for m in "AB"] + [Line2D([], [], marker="+", ls="", color="#c9a700", label="TRA işareti")],
               ncol=3, loc="lower center", bbox_to_anchor=(.5, -.045))
    fig.tight_layout(w_pad=.4, h_pad=.6)
    viz.save(fig, config.PRIVATE, "error_gallery")
    pd.DataFrame(log).to_csv(config.RESULTS / "controls" / "error_gallery.csv", index=False)
    run.info("Hata galerisi:\n" + pd.DataFrame(log).to_string())


def preprocessing_example(chosen):
    fig, axes = plt.subplots(2, 3, figsize=(viz.COL, 2.75))
    for i, (s, f) in enumerate(chosen.items()):
        img = io.read_image(s, f)
        show(axes[i, 0], rgb(img, (0, 255)), f"{s}: ham (0–255)")
        show(axes[i, 1], rgb(F.preprocess_version(img, "minmax")[0], (0, 1)), "min–maks")
        show(axes[i, 2], rgb(F.preprocess_version(img, "clahe")[0], (0, 1)), "CLAHE")
    fig.tight_layout(w_pad=.3, h_pad=1.6)
    viz.save(fig, config.PRIVATE, "preprocessing_example")


def normalization_example(chosen):
    """D15: çekirdek içi normalizasyon ve normalize GLCM; sekans başına medyan alanlı bir çekirdek (B)."""
    cells = pd.read_csv(config.ROOT / "cells.csv", dtype={"sequence": str})
    r0 = config.CFG["intensity_range"]
    fig, axes = plt.subplots(2, 4, figsize=(viz.TWOCOL, 3.3))
    for i, (s, f) in enumerate(chosen.items()):
        q = cells[(cells.method == "B") & (cells.sequence == s) & (cells.frame == f) & (cells.valid == 1)]
        o = q.loc[(q.int_mean - q.int_mean.median()).abs().idxmin()]
        sl = np.s_[int(o.bbox_r0):int(o.bbox_r1), int(o.bbox_c0):int(o.bbox_c1)]
        m = io.read_objects("B", s, f)[sl] == o.object_id
        x = io.read_image(s, f)[sl].astype(float)
        qa, qb = F.quantize(x, r0["lo"], r0["hi"], 32), F.quantize(x, o.norm_m, o.norm_M, 32)
        for j, (z, t) in enumerate(((qa, "ortak aralık (D06/D07)"), (qb, "çekirdek içi (D15)"))):
            show(axes[i, 2 * j], np.where(m, z, np.nan) / 31, f"{s}: {t}")
            axes[i, 2 * j].images[0].set_clim(0, 1); axes[i, 2 * j].set_facecolor("#f0f0f0")
            g = F.glcm(z, m, (0, 1), 32)
            ax = axes[i, 2 * j + 1]
            ax.imshow(np.log10(g + 1e-5), cmap=viz.SEQ, origin="lower"); ax.grid(False)
            ax.set_title(f"GLCM 0°, kontrast {F.glcm_props(g)[0]:.2f}", fontsize=7); ax.set(xticks=[0, 15, 31], yticks=[0, 15, 31])
    fig.tight_layout(w_pad=.5)
    viz.save(fig, config.PRIVATE, "normalization_example")


def vote_example(run):
    """D16'da oy farkı en küçük test karesi: her çekirdeğin oyu renkli."""
    p = pd.read_csv(config.ROOT / "predictions.csv", dtype={"sequence": str})
    v = p[(p.experiment == "D16") & (p.split == "test") & (p.reason != "karar yok")].copy()
    v["margin"] = (v.n0 - v.n1).abs() / (v.n0 + v.n1)
    r = v.sort_values(["margin", "method", "sequence", "frame"]).iloc[0]
    d = p[(p.experiment == "D15") & (p.method == r.method) & (p.sequence == r.sequence) & (p.frame == r.frame)].set_index("object_id").pred_class
    lab, img = io.read_objects(r.method, r.sequence, int(r.frame)), io.read_image(r.sequence, int(r.frame))
    out = rgb(img)
    edge = find_boundaries(lab, mode="thick")
    for o in range(1, int(lab.max()) + 1):
        c = viz.CLASS[int(d[o])] if o in d.index else "#bdbdbd"
        out[edge & (lab == o)] = plt.matplotlib.colors.to_rgb(c)
    fig, ax = plt.subplots(figsize=(viz.COL, 3.3))
    show(ax, out, f"{r.method}-D16, {r.sequence}/t{int(r.frame):03d}: n₀={int(r.n0)}, n₁={int(r.n1)} → sekans 0{int(float(r.pred_class)) + 1}")
    ax.legend(handles=[Line2D([], [], color=viz.CLASS[k], label=f"{viz.CLASS_NAME[k]} oyu") for k in (0, 1)] + [Line2D([], [], color="#bdbdbd", label="kenarda, oy yok")],
              ncol=3, loc="upper center", bbox_to_anchor=(.5, -.01), fontsize=6.5)
    viz.save(fig, config.PRIVATE, "vote_example")
    r.to_json(config.RESULTS / "classification" / "vote_example.json", force_ascii=False, indent=1)
    run.info(f"Oylama örneği: {r.to_dict()}")


if __name__ == "__main__":
    viz.style()
    with RunLogger("s10_image_figures") as run:
        lock.verify_and_grant()
        cfg, seg = config.load(), pd.read_csv(config.ROOT / "segmentation.csv", dtype={"sequence": str})
        chosen = masks_compare(cfg, seg)
        run.event("chosen_frames", **{f"s{k}": v for k, v in chosen.items()})
        overlays(chosen); cleaning(cfg, chosen); error_gallery(run); preprocessing_example(chosen); normalization_example(chosen); vote_example(run)
        run.info("Özel şekiller figures/private altına yazıldı")
