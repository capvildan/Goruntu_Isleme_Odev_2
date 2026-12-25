"""F9: veri görüntüsü içermeyen bütün grafikler ve şemalar (figures/charts, figures/diagrams).

Her fonksiyon tek bir şekil üretir; girdi dosyaları docs/LOG_GORSEL_ESLEME.md içinde listelenir.
"""
import json
import sys

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from nucseq import config, features as F, model, viz
from nucseq.runlog import RunLogger

plt = viz.plt
R, ROOT = config.RESULTS, config.ROOT
STR = {"sequence": str}
M, C = viz.METHOD, viz.CLASS
LIGHT = {"A": "#b6d5f8", "B": "#fbc7ab"}


def rd(path, **k):
    return pd.read_csv(ROOT / path, dtype=STR, **k)


def method_legend(ax, **k):
    ax.legend(handles=[Patch(color=M[m], label=viz.METHOD_NAME[m]) for m in "AB"], **k)


def valid_cells():
    c = rd("cells.csv")
    return c[c.valid == 1]


# ================================================================== veri
def split_timeline():
    d = rd("split.csv")
    fig, ax = plt.subplots(figsize=(viz.TWOCOL, 1.75))
    for y, s in ((1, "01"), (0, "02")):
        q = d[d.sequence == s]
        ax.bar(q.frame, 0.52, bottom=y - 0.26, width=0.86, color=q.split.map(viz.GROUP))
        g = q[q["gt"] == 1]
        ax.scatter(g.frame, [y + 0.36] * len(g), marker="v", s=11, color=[viz.INK if t == "tam" else "#9a9a9a" for t in g.gt_coverage], lw=0)
        v = q[q.vize_group.fillna("") != ""]
        ax.scatter(v.frame, [y - 0.36] * len(v), marker="^", s=11, color="#ec4647", lw=0)
    ax.set(yticks=[0, 1], yticklabels=["Sekans 02", "Sekans 01"], xlabel="Kare numarası", xlim=(-1, 92), ylim=(-0.55, 1.55), xticks=range(0, 92, 10))
    ax.grid(False)
    h = [Patch(color=viz.GROUP[g], label=viz.GROUP_NAME[g]) for g in ("test", "val", "dev", "buffer")]
    h += [Line2D([], [], marker="v", ls="", color=viz.INK, ms=4, label="GT/SEG, tam kapsam"),
          Line2D([], [], marker="v", ls="", color="#9a9a9a", ms=4, label="GT/SEG, kısmi"),
          Line2D([], [], marker="^", ls="", color="#ec4647", ms=4, label="Vizede kullanılan kare")]
    ax.legend(handles=h, ncol=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handletextpad=0.4)
    viz.save(fig, config.CHARTS, "split_timeline")


def frame_intensity():
    d = rd("split.csv")
    fig, ax = plt.subplots(figsize=(viz.COL, 2.0))
    for g in ("test", "val", "dev"):
        a, b = config.CFG["split"][g]
        ax.axvspan(a - .5, b + .5, color=viz.GROUP[g], alpha=0.08, lw=0)
        ax.text((a + b) / 2, 0.985, viz.GROUP_NAME[g], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.5, color=viz.MUTED)
    for s, k in config.CLASS.items():
        q = d[d.sequence == s]
        ax.plot(q.frame, q["mean"], color=C[k], label=viz.CLASS_NAME[k])
    ax.set(xlabel="Kare numarası", ylabel="Ortalama yoğunluk (0–255)", ylim=(0, d["mean"].max() * 1.25))
    ax.legend(loc="center right")
    viz.save(fig, config.CHARTS, "frame_intensity")


def track_overlap():
    d = rd("results/inventory/track_overlap.csv")
    names = {("test", "val"): "Test ile doğrulama", ("test", "dev"): "Test ile geliştirme", ("val", "dev"): "Doğrulama ile geliştirme"}
    fig, ax = plt.subplots(figsize=(viz.COL, 1.7))
    for i, (k, n) in enumerate(names.items()):
        for j, s in enumerate(config.SEQUENCES):
            r = d[(d.sequence == s) & (d.block_a == k[0]) & (d.block_b == k[1])].iloc[0]
            y = 2 - i + (0.18 if j == 0 else -0.18)
            ax.barh(y, 100 * r.shared_of_a, height=0.3, color=C[config.CLASS[s]])
            ax.text(100 * r.shared_of_a + 1, y, f"{r.shared}/{r.n_a}", va="center", fontsize=6.5)
    ax.set(yticks=[2, 1, 0], yticklabels=names.values(), xlabel="İlk bloktaki izlerin ikinci blokta da görülme oranı (%)", xlim=(0, 112))
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=C[k], label=viz.CLASS_NAME[k]) for k in (0, 1)], ncol=2, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    viz.save(fig, config.CHARTS, "track_overlap")


# ================================================================== segmentasyon
def training_curves():
    d = pd.read_csv(ROOT / "training.csv")
    best = int(d.loc[d.val_dice.idxmax(), "epoch"])
    fig, axes = plt.subplots(1, 2, figsize=(viz.TWOCOL, 2.1))
    for ax, k, t in zip(axes, ("loss", "dice"), ("BCE + Dice kaybı", "Dice (referans: ST)")):
        ax.plot(d.epoch, d[f"train_{k}"], color="#257de0", marker="o", ms=3, label="Eğitim")
        ax.plot(d.epoch, d[f"val_{k}"], color="#f47230", marker="o", ms=3, label="Doğrulama")
        ax.axvline(best, color=viz.MUTED, lw=1.1, ls=(0, (5, 3)))
        ax.set_title(t); ax.set_xlabel("Epoch")
        ax.set_xlim(0.5, len(d) + 0.5)
    v = d.val_dice.max()
    axes[1].annotate(f"seçilen epoch {best}\nDice {v:.4f}", (best, v), xytext=(-8, -30), textcoords="offset points", ha="right", fontsize=7,
                     arrowprops=dict(arrowstyle="-", color=viz.MUTED, lw=0.7))
    axes[0].legend()
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "training_curves")


def tuning():
    fig, axes = plt.subplots(1, 3, figsize=(viz.TWOCOL, 2.25), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    t = pd.read_csv(R / "segmentation" / "tuning_A_raw.csv")
    ax = axes[0]
    ramp = {0.03: "#84b9f3", 0.05: "#338ced", 0.10: "#0e3d7e"}
    best = t[t.selected == 1].iloc[0]
    q = t[(t.gauss_ksize == best.gauss_ksize) & (t.block_size == best.block_size)]
    for c, g in q.groupby("c"):
        ax.plot(g.min_area, g.f1, color=ramp[round(c, 2)], marker="o", ms=3.5, label=f"c = {c:.2f}")
    v = t[(t.gauss_ksize == 0) & (t.block_size == 151) & (t.c == 0.05) & (t.min_area == 100)].iloc[0]
    ax.scatter(100, v.f1, marker="X", s=42, color="#ec4647", zorder=5, lw=0, label="Vize ayarı")
    ax.set(title=f"A: ham maske (Gauss {int(best.gauss_ksize)}, blok {int(best.block_size)})", xlabel="En küçük alan (piksel²)", ylabel="Nesne F1 (doğrulama)")
    ax.legend(fontsize=6.5)
    for ax, m in zip(axes[1:], "AB"):
        p = pd.read_csv(R / "segmentation" / f"tuning_{m}_post.csv")
        h = p.groupby(["open_radius", "min_distance"]).f1.max().unstack()
        im = ax.imshow(h, cmap=viz.SEQ, aspect="auto", vmin=h.values.min() - 0.02, vmax=h.values.max() + 0.01)
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                dark = im.norm(h.values[i, j]) > 0.55
                ax.text(j, i, f"{h.values[i, j]:.3f}", ha="center", va="center", fontsize=6.5, color="white" if dark else viz.INK)
        s = p[p.selected == 1].iloc[0]
        ax.add_patch(plt.Rectangle((list(h.columns).index(s.min_distance) - .5, list(h.index).index(s.open_radius) - .5), 1, 1, fill=False, ec=viz.INK, lw=1.4))
        ax.set(xticks=range(h.shape[1]), xticklabels=["yok" if c == 0 else int(c) for c in h.columns], yticks=range(h.shape[0]),
               yticklabels=[int(i) for i in h.index], xlabel="Watershed en küçük tepe uzaklığı", ylabel="Açma yarıçapı", title=f"{m}: son işlem")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "tuning")


def counts_timeline():
    d = rd("segmentation.csv")
    fig, axes = plt.subplots(2, 2, figsize=(viz.TWOCOL, 3.3), sharey="row", gridspec_kw=dict(width_ratios=[17, 16]))
    for i, s in enumerate(config.SEQUENCES):
        for j, g in enumerate(("test", "val")):
            ax, q = axes[i, j], d[(d.sequence == s) & (d.split == g)]
            r = q[q.method == "A"]
            ax.plot(r.frame, r.n_ref, color=viz.INK, lw=2.2, label="Referans (TRA)")
            for m in "AB":
                k = q[q.method == m]
                ax.plot(k.frame, k.n_pred, color=M[m], marker="o", ms=3.2, lw=1.3, label=viz.METHOD_NAME[m])
            ax.set_title(f"Sekans {s}, {viz.GROUP_NAME[g].lower()}")
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True)); ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=5))
            if j == 0:
                ax.set_ylabel("Çekirdek sayısı")
            if i == 1:
                ax.set_xlabel("Kare numarası")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "counts_timeline")


def dice_frames():
    d = rd("segmentation.csv")
    d = d[d.split == "test"]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(viz.TWOCOL, 2.1))
    for ax, c, t in zip(axes, ("dice_st", "precision_st", "recall_st"), ("Dice", "Kesinlik", "Duyarlılık")):
        for i, s in enumerate(config.SEQUENCES):
            for m in "AB":
                v = d[(d.sequence == s) & (d.method == m)][c].to_numpy()
                x = i + (-0.18 if m == "A" else 0.18)
                ax.scatter(x + rng.uniform(-.07, .07, len(v)), v, s=11, color=M[m], alpha=0.65, lw=0)
                ax.plot([x - .13, x + .13], [v.mean()] * 2, color=viz.INK, lw=1.6)
        ax.set(xticks=[0, 1], xticklabels=["Sekans 01", "Sekans 02"], title=f"{t} (ST, 17 kare/sekans)", xlim=(-.5, 1.5))
        ax.grid(axis="x", visible=False)
    method_legend(axes[0], loc="best")
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "dice_frames")


def error_types():
    d = rd("results/segmentation/summary.csv")
    d = d[(d.split == "test") & (d.sequence != "toplam")]
    kinds = [("missed", "Kaçırma"), ("merged", "Birleşme"), ("split_parts", "Parçalanma"), ("spurious", "Fazladan")]
    fig, axes = plt.subplots(1, 2, figsize=(viz.COL, 1.75), sharey=True)
    top = max(d[k].max() for k, _ in kinds)
    for ax, s in zip(axes, config.SEQUENCES):
        for i, (k, _) in enumerate(kinds):
            for m in "AB":
                v = int(d[(d.sequence == s) & (d.method == m)][k].iloc[0])
                y = 3 - i + (0.19 if m == "A" else -0.19)
                ax.barh(y, v, height=0.32, color=M[m])
                ax.text(v + top * 0.02, y, v, va="center", fontsize=6.5)
        ax.set(yticks=[3, 2, 1, 0], yticklabels=[n for _, n in kinds], title=f"Sekans {s}", xlabel="Nesne sayısı", xlim=(0, top * 1.2 + 1))
        ax.grid(axis="y", visible=False)
    fig.legend(handles=[Patch(color=M[m], label=viz.METHOD_NAME[m]) for m in "AB"], ncol=2, loc="upper center", bbox_to_anchor=(0.55, 1.08))
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "error_types")


def timing():
    d = rd("results/segmentation/objects.csv")
    g = d.groupby("method")[["ms_raw", "ms_post"]].mean()
    fig, ax = plt.subplots(figsize=(viz.COL, 1.15))
    for y, m in ((1, "A"), (0, "B")):
        a, b = g.loc[m]
        ax.barh(y, a, height=0.45, color=M[m]); ax.barh(y, b, left=a + g.values.sum(1).max() * .004, height=0.45, color=LIGHT[m])
        ax.text(a + b, y, f"  {a + b:,.0f} ms".replace(",", "."), va="center", fontsize=7)
    ax.set(yticks=[1, 0], yticklabels=[viz.METHOD_NAME[m] for m in "AB"], xlabel="ms/kare (aynı işlemci, 164 kare ortalaması)", xlim=(0, g.sum(axis=1).max() * 1.2))
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color="#8a8a8a", label="Ön işleme + tahmin"), Patch(color="#d4d4d4", label="Son işlem")], ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    viz.save(fig, config.CHARTS, "timing")


# ================================================================== öznitelikler
def selected_trio(sel):
    """Her aileden A ve B Fisher ortalaması en yüksek öznitelik."""
    q = sel[sel.unit == "çekirdek"].groupby(["feature", "family"]).fisher.mean().reset_index()
    return [q[q.family == f].sort_values("fisher").feature.iloc[-1] for f in ("yoğunluk", "şekil", "doku")]


def distributions():
    c = valid_cells(); c = c[c.split == "dev"]
    trio = selected_trio(rd("selection.csv"))
    fig, axes = plt.subplots(4, 3, figsize=(viz.TWOCOL, 5.0), gridspec_kw=dict(height_ratios=[2, .9, 2, .9]))
    for i, m in enumerate("AB"):
        for j, f in enumerate(trio):
            q = c[c.method == m]
            bins = np.linspace(*np.nanpercentile(c[f], [0.2, 99.5]), 36)
            ax, bx = axes[2 * i, j], axes[2 * i + 1, j]
            v = [q[q.class_id == k][f].dropna().to_numpy() for k in (0, 1)]
            for k in (0, 1):
                ax.hist(v[k], bins, density=True, color=C[k], alpha=0.45); ax.hist(v[k], bins, density=True, histtype="step", color=C[k], lw=1.2)
            b = bx.boxplot(v, orientation="horizontal", widths=0.6, patch_artist=True, flierprops=dict(marker=".", ms=2, mec="#9a9a9a"), medianprops=dict(color=viz.INK, lw=1.3))
            for k in (0, 1):
                b["boxes"][k].set(facecolor=C[k], alpha=0.55, lw=0)
            ax.set_title(f"{m}: {F.NAMES[f]}"); ax.set_yticks([]); ax.set_xlim(bins[0], bins[-1]); bx.set_xlim(bins[0], bins[-1])
            ax.tick_params(labelbottom=False); bx.set(yticks=[1, 2], yticklabels=["01", "02"]); bx.grid(axis="y", visible=False)
            if j == 0:
                ax.set_ylabel("Yoğunluk (olasılık)")
    fig.legend(handles=[Patch(color=C[k], label=viz.CLASS_NAME[k]) for k in (0, 1)], ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(h_pad=0.4)
    viz.save(fig, config.CHARTS, "distributions")


def weak_pair(q):
    """Tek başına zayıf (Fisher < medyan) iki ölçüden, birlikte en yüksek geliştirme BA'sını veren çift."""
    y = q.class_id.to_numpy()
    fi = {f: model.fisher_cohen(q[q.class_id == 0][f].dropna().to_numpy(), q[q.class_id == 1][f].dropna().to_numpy())[0] for f in F.FEATURES}
    weak = [f for f in F.FEATURES if fi[f] < np.median(list(fi.values()))]
    ba = lambda cols: model.class_metrics(y, model.NearestCentroid.fit(q, cols).predict(q).pred)["balanced_accuracy"]  # noqa: E731
    one = {f: ba([f]) for f in weak}
    gain = {(a, b): ba([a, b]) for i, a in enumerate(weak) for b in weak[i + 1:]}
    a, b = max(gain, key=lambda k: gain[k] - max(one[k[0]], one[k[1]]))
    return a, b, one[a], one[b], gain[a, b]


def scatter_pair():
    c = valid_cells(); c = c[c.split == "dev"]
    fig, axes = plt.subplots(1, 2, figsize=(viz.TWOCOL, 2.7))
    out = {}
    for ax, m in zip(axes, "AB"):
        q = c[c.method == m]
        a, b, o1, o2, g = weak_pair(q)
        out[m] = dict(x=a, y=b, ba_x=o1, ba_y=o2, ba_pair=g)
        for k in (0, 1):
            z = q[q.class_id == k]
            ax.scatter(z[a], z[b], s=6, color=C[k], alpha=0.35, lw=0, label=viz.CLASS_NAME[k])
        ax.set(xlabel=F.NAMES[a], ylabel=F.NAMES[b], title=f"{m}: tek tek {o1:.2f} ve {o2:.2f}, birlikte {g:.2f} (geliştirme BA)",
               xlim=np.nanpercentile(q[a], [.3, 99.7]), ylim=np.nanpercentile(q[b], [.3, 99.7]))
    axes[0].legend(markerscale=2.2)
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "scatter_pair")
    (R / "features" / "scatter_pair.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


def correlation():
    c = valid_cells(); c = c[c.split == "dev"]
    fig, axes = plt.subplots(1, 2, figsize=(viz.TWOCOL, 3.75), sharey=True)
    for ax, m in zip(axes, "AB"):
        r = c[c.method == m][F.FEATURES].corr(method="spearman").to_numpy()
        im = ax.imshow(r, cmap=viz.DIV, vmin=-1, vmax=1)
        for k in (7.5, 15.5):
            ax.axhline(k, color="white", lw=1.6); ax.axvline(k, color="white", lw=1.6)
        n = [F.NAMES[f] for f in F.FEATURES]
        ax.set(xticks=range(24), yticks=range(24), title=viz.METHOD_NAME[m]); ax.set_xticklabels(n, rotation=90, fontsize=6); ax.set_yticklabels(n, fontsize=6)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.015, aspect=30); cb.outline.set_visible(False); cb.set_label("Spearman ρ (geliştirme)")
    viz.save(fig, config.CHARTS, "correlation")


def ranking():
    s = rd("selection.csv"); s = s[s.unit == "çekirdek"]
    fig, ax = plt.subplots(figsize=(viz.TWOCOL, 3.3))
    rk = {m: s[s.method == m].set_index("feature").fisher_rank for m in "AB"}
    fi = {m: s[s.method == m].set_index("feature").fisher for m in "AB"}
    used = [f for f in F.FEATURES if min(rk["A"].get(f, 99), rk["B"].get(f, 99)) <= 10]
    low = 11
    pos = {}
    for m in "AB":
        out = sorted([f for f in used if not rk[m][f] <= 10], key=lambda f: rk[m][f])
        pos[m] = {f: rk[m][f] if rk[m][f] <= 10 else low + 0.3 + i for i, f in enumerate(out)} | {f: rk[m][f] for f in used if rk[m][f] <= 10}
    for f in used:
        col = viz.FAMILY[F.FAMILY[f]]
        ax.plot([0, 1], [pos["A"][f], pos["B"][f]], color=col, lw=1.6, marker="o", ms=5, mec="white", mew=1, alpha=.95)
        for x, m, ha in ((-0.03, "A", "right"), (1.03, "B", "left")):
            t = f"{F.NAMES[f]}  ({fi[m][f]:.2f})"
            ax.text(x, pos[m][f], (f"{t}  {int(rk[m][f])}." if m == "A" else f"{int(rk[m][f])}.  {t}"), ha=ha, va="center", fontsize=7)
    ax.axhline(10.6, color=viz.AXIS, lw=0.8)
    ax.invert_yaxis(); ax.set_xlim(-0.75, 1.75); ax.axis("off")
    for x, m in ((0, "A"), (1, "B")):
        ax.text(x, 0.05, viz.METHOD_NAME[m], ha="center", fontsize=8.5, fontweight="semibold")
    ax.legend(handles=[Patch(color=v, label=k.capitalize()) for k, v in viz.FAMILY.items()], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    viz.save(fig, config.CHARTS, "ranking")


def fisher_bars():
    s = rd("selection.csv"); s = s[s.unit == "çekirdek"]
    fig, axes = plt.subplots(1, 2, figsize=(viz.TWOCOL, 3.5))
    for ax, m in zip(axes, "AB"):
        q = s[s.method == m].sort_values("fisher_rank")
        y = np.arange(len(q))[::-1]
        ax.barh(y, q.fisher, height=0.68, color=q.family.map(viz.FAMILY), alpha=1)
        for yy, r in zip(y, q.itertuples()):
            ax.text(r.fisher, yy, f"  {r.fisher:.3f}" + (f"  [{int(r.order)}]" if r.order <= 10 else ""), va="center", fontsize=5.8)
        ax.set(yticks=y, title=f"{viz.METHOD_NAME[m]}", xlabel="Fisher puanı (geliştirme)", xlim=(0, q.fisher.max() * 1.28)); ax.set_yticklabels(q.feature.map(F.NAMES), fontsize=6.2)
        ax.grid(axis="y", visible=False)
    axes[1].legend(handles=[Patch(color=v, label=k.capitalize()) for k, v in viz.FAMILY.items()], loc="lower right")
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "fisher_bars")


def glcm_settings():
    d = pd.read_csv(R / "features" / "glcm_experiment.csv")
    d["lab"] = [f"L={a}, d={b}" for a, b in zip(d.levels, d.distance)]
    fig, axes = plt.subplots(1, 3, figsize=(viz.TWOCOL, 1.95), sharey=True)
    y = {k: 3 - i for i, k in enumerate(d.lab.unique())}
    for ax, k, t in zip(axes[:2], ("contrast", "homogeneity"), ("Kontrast", "Homojenlik")):
        for r in d.itertuples():
            yy = y[r.lab] + (0.15 if r.method == "A" else -0.15)
            a, b = getattr(r, f"{k}_01"), getattr(r, f"{k}_02")
            ax.plot([a, b], [yy, yy], color="#bdbdbd", lw=1.2, zorder=1)
            for v, c in ((a, 0), (b, 1)):
                ax.scatter(v, yy, color=C[c], s=22, marker="o" if r.method == "A" else "s", lw=0, zorder=2)
        ax.set_title(f"{t} (sınıf ortalaması)")
    for r in d.itertuples():
        yy = y[r.lab] + (0.17 if r.method == "A" else -0.17)
        axes[2].barh(yy, r.contrast_fisher, height=0.3, color=M[r.method])
        axes[2].text(r.contrast_fisher, yy, f" {r.usable}/{r.n}", va="center", fontsize=6)
    axes[2].set_title("Kontrast Fisher (yanında kullanılabilir n)"); axes[2].set_xlim(0, d.contrast_fisher.max() * 1.3)
    axes[0].set(yticks=list(y.values()), yticklabels=list(y))
    h = [Patch(color=C[k], label=viz.CLASS_NAME[k]) for k in (0, 1)] + [Line2D([], [], marker=s, ls="", color=viz.MUTED, ms=4, label=viz.METHOD_NAME[m]) for m, s in (("A", "o"), ("B", "s"))]
    fig.legend(handles=h, ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.09))
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "glcm_settings")


# ================================================================== sınıflandırma
def experiments():
    d = pd.read_csv(ROOT / "metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(viz.TWOCOL, 3.35), sharey=True)
    ex = [f"D{i:02d}" for i in range(1, 17)]
    name = dict(D01="yoğunluk (8)", D02="şekil (8)", D03="doku (8)", D04="yoğ.+şekil (16)", D05="yoğ.+doku (16)", D06="şekil+doku (16)", D07="tümü (24)",
                D08="seçilmiş 10", D09="seçilmiş 5", D10="seçilmiş 3", D11="tek eşik", D12="kare: oylama", D13="kare: 72 özet", D14="kare: seçilmiş 10",
                D15="şekil+norm. doku", D16="kare: D15 oyu")
    for ax, g in zip(axes, ("val", "test")):
        q = d[d.split == g].pivot(index="experiment", columns="method", values="balanced_accuracy")
        for i, e in enumerate(ex):
            y = 15 - i
            if e in ("D12", "D13", "D14", "D16"):
                ax.axhspan(y - .5, y + .5, color="#f4f4f4", lw=0)
            a, b = q.loc[e, "A"], q.loc[e, "B"]
            ax.plot([a, b], [y, y], color="#bdbdbd", lw=1.3, zorder=1)
            ax.scatter(a, y, s=30, color=M["A"], zorder=3, ec="white", lw=.8); ax.scatter(b, y, s=30, color=M["B"], zorder=2, ec="white", lw=.8)
        ax.axvline(0.5, color=viz.MUTED, lw=1, ls=(0, (5, 3)))
        ax.set(title=viz.GROUP_NAME[g], xlabel="Dengeli doğruluk", xlim=(min(.4, d.balanced_accuracy.min() - .03), 1.02), ylim=(-.6, 15.6))
        ax.grid(axis="y", visible=False)
    axes[0].set(yticks=range(15, -1, -1)); axes[0].set_yticklabels([f"{e}  {name[e]}" for e in ex], fontsize=6.8)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=M[m], label=viz.METHOD_NAME[m]) for m in "AB"] + [Patch(color="#efefef", label="Kare düzeyi")],
               ncol=3, loc="upper center", bbox_to_anchor=(0.56, 1.04))
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "experiments")


def confusions():
    d = pd.read_csv(ROOT / "metrics.csv"); d = d[d.split == "test"].set_index(["method", "experiment"])
    ex = ["D06", "D07", "D12", "D14", "D15", "D16"]
    fig, axes = plt.subplots(2, 6, figsize=(viz.TWOCOL, 2.75))
    for i, m in enumerate("AB"):
        for j, e in enumerate(ex):
            r, ax = d.loc[(m, e)], axes[i, j]
            frame = r.unit == "kare"
            a = np.array([[r.c00, r.c01, r.c0_none], [r.c10, r.c11, r.c1_none]], int)[:, :3 if frame else 2]
            z = a / a.sum(1, keepdims=True)
            ax.imshow(z, cmap=viz.SEQ, vmin=0, vmax=1.15, aspect="auto")
            for (y, x), v in np.ndenumerate(a):
                ax.text(x, y, v, ha="center", va="center", fontsize=8, color="white" if z[y, x] > .55 else viz.INK)
            ax.set_title(f"{m}-{e}", fontsize=8)
            ax.set(xticks=range(a.shape[1]), yticks=[0, 1]); ax.set_xticklabels(["01", "02", "yok"][:a.shape[1]]); ax.set_yticklabels(["01", "02"] if j == 0 else [])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 1:
                ax.set_xlabel("Tahmin", fontsize=7)
        axes[i, 0].set_ylabel("Gerçek", fontsize=7)
    fig.tight_layout(w_pad=0.6)
    viz.save(fig, config.CHARTS, "confusions")


def d15_comparison():
    d = pd.read_csv(ROOT / "metrics.csv")
    ex = {"D06": "#84b9f3", "D07": "#1b64be", "D15": "#f2a600"}
    fig, axes = plt.subplots(1, 2, figsize=(viz.TWOCOL, 2.0), sharey=True)
    for ax, k, t in zip(axes, ("balanced_accuracy", "f1"), ("Dengeli doğruluk", "F1 (pozitif: sekans 02)")):
        for i, (m, g) in enumerate((("A", "val"), ("A", "test"), ("B", "val"), ("B", "test"))):
            for j, (e, c) in enumerate(ex.items()):
                v = d[(d.method == m) & (d.split == g) & (d.experiment == e)][k].iloc[0]
                x = i + (j - 1) * 0.27
                ax.bar(x, v, width=0.24, color=c); ax.text(x, v + .012, f"{v:.2f}", ha="center", fontsize=5.8)
        ax.set(xticks=range(4), xticklabels=["A doğrulama", "A test", "B doğrulama", "B test"], title=t, ylim=(0, 1.08)); ax.grid(axis="x", visible=False)
    fig.legend(handles=[Patch(color=c, label=f"{e} ({n})") for (e, c), n in zip(ex.items(), ("şekil + ortak doku", "+ yoğunluk", "şekil + normalize doku"))],
               ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "d15_comparison")


def votes():
    p = rd("predictions.csv"); p = p[(p.experiment == "D16") & (p.split == "test")]
    fig, axes = plt.subplots(2, 2, figsize=(viz.TWOCOL, 2.9), sharey=True, sharex=True)
    for i, m in enumerate("AB"):
        for j, s in enumerate(config.SEQUENCES):
            q, ax = p[(p.method == m) & (p.sequence == s)], axes[i, j]
            ax.bar(q.frame, q.n0, width=.74, color=C[0]); ax.bar(q.frame, -q.n1, width=.74, color=C[1])
            ax.axhline(0, color=viz.INK, lw=.8)
            bad = q[pd.to_numeric(q.pred_class, errors="coerce") != q.true_class]
            ax.scatter(bad.frame, [ax.get_ylim()[1]] * len(bad), marker="x", s=16, color="#ec4647", clip_on=False, lw=1.2)
            ax.set_title(f"{m}-D16, gerçek sınıf: sekans {s}  ({len(q) - len(bad)}/{len(q)} doğru)")
            if j == 0:
                ax.set_ylabel("Oy sayısı")
            if i == 1:
                ax.set_xlabel("Test karesi")
            ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}")
    fig.legend(handles=[Patch(color=C[0], label="Sekans 01 oyu (n₀)"), Patch(color=C[1], label="Sekans 02 oyu (n₁)"),
                        Line2D([], [], marker="x", ls="", color="#ec4647", ms=4, label="Yanlış kare kararı")], ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "votes")


def dimension():
    d = pd.read_csv(ROOT / "metrics.csv")
    seq = [("D11", 1), ("D10", 3), ("D09", 5), ("D08", 10), ("D07", 24)]
    fig, axes = plt.subplots(1, 2, figsize=(viz.COL, 1.9), sharey=True)
    for ax, g in zip(axes, ("val", "test")):
        for m in "AB":
            v = [d[(d.method == m) & (d.split == g) & (d.experiment == e)].balanced_accuracy.iloc[0] for e, _ in seq]
            ax.plot(range(5), v, color=M[m], marker="o", ms=4, label=viz.METHOD_NAME[m])
        ax.set(xticks=range(5), xticklabels=[n for _, n in seq], title=viz.GROUP_NAME[g], xlabel="Öznitelik sayısı")
    axes[0].set_ylabel("Dengeli doğruluk"); axes[0].legend(fontsize=6.5)
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "dimension")


# ================================================================== kontroller ve bonuslar
def preprocessing():
    d = pd.read_csv(R / "controls" / "preprocessing.csv")
    ver = {"raw": ("Ham", "#84b9f3"), "minmax": ("Min–maks", "#338ced"), "clahe": ("CLAHE", "#0e3d7e")}
    fig, ax = plt.subplots(figsize=(viz.COL, 1.9))
    for i, (m, g) in enumerate((("A", "val"), ("A", "test"), ("B", "val"), ("B", "test"))):
        for j, (v, (n, c)) in enumerate(ver.items()):
            y = d[(d.method == m) & (d.split == g) & (d.version == v)].balanced_accuracy.iloc[0]
            ax.bar(i + (j - 1) * .27, y, width=.24, color=c); ax.text(i + (j - 1) * .27, y + .012, f"{y:.2f}", ha="center", fontsize=5.8)
    ax.set(xticks=range(4), xticklabels=["A doğr.", "A test", "B doğr.", "B test"], ylabel="D07 dengeli doğruluk", ylim=(0, 1.08)); ax.grid(axis="x", visible=False)
    ax.legend(handles=[Patch(color=c, label=n) for n, c in ver.values()], ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0))
    viz.save(fig, config.CHARTS, "preprocessing")


def boundary():
    d = rd("results/controls/boundary_objects.csv")
    fs = list(d.feature.unique())
    fig, ax = plt.subplots(figsize=(viz.COL, 2.1))
    for i, f in enumerate(fs):
        for m in "AB":
            v = 100 * d[(d.feature == f) & (d.method == m)].rel_diff.dropna().to_numpy()
            y = len(fs) - 1 - i + (.17 if m == "A" else -.17)
            q1, q2, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([q1, q3], [y, y], color=M[m], lw=4, alpha=.35, solid_capstyle="butt"); ax.scatter(q2, y, color=M[m], s=20, zorder=3, lw=0)
    ax.set(yticks=range(len(fs) - 1, -1, -1), yticklabels=[F.NAMES[f] for f in fs], xlabel="GT'ye göre göreli mutlak fark (%), medyan ve çeyrekler"); ax.set_xlim(left=0)
    ax.grid(axis="y", visible=False); method_legend(ax, loc="best")
    viz.save(fig, config.CHARTS, "boundary")


def visual_guess():
    d = pd.read_csv(R / "controls" / "visual_guess_comparison.csv", dtype={"sequence": str})
    rows = [("Gerçek", "true_class"), ("İnsan", "human"), ("A-D12", "A_D12"), ("B-D12", "B_D12")]
    fig, ax = plt.subplots(figsize=(viz.COL, 1.35))
    for i, (_, k) in enumerate(rows):
        for j, r in d.iterrows():
            v = r[k]
            ax.add_patch(FancyBboxPatch((j - .42, 3 - i - .38), .84, .76, boxstyle="round,pad=0,rounding_size=0.1", lw=0, fc=C[int(v)] if v == v else "#d9d9d9"))
            ax.text(j, 3 - i, f"0{int(v) + 1}" + ("" if v == r.true_class else " ✗") if v == v else "yok", ha="center", va="center", fontsize=6.5, color="white")
    ax.set(xlim=(-.6, 9.6), ylim=(-.6, 3.6), xticks=range(10), xticklabels=d.code, yticks=[3, 2, 1, 0], yticklabels=[n for n, _ in rows]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    viz.save(fig, config.CHARTS, "visual_guess")


def bonuses():
    fig, axes = plt.subplots(1, 3, figsize=(viz.TWOCOL, 2.2), gridspec_kw=dict(width_ratios=[1.05, 1, 1.35]))
    a = pd.read_csv(R / "bonus" / "b1_reference_masks.csv")
    col = {"A": M["A"], "B": M["B"], "GT": viz.INK}
    ax = axes[0]
    for i, r in enumerate(a.itertuples()):
        for j, v in enumerate((r.balanced_accuracy, r.f1)):
            ax.bar(j + (i - 1) * .27, v, width=.24, color=col[r.mask]); ax.text(j + (i - 1) * .27, v + .015, f"{v:.2f}", ha="center", fontsize=6)
    ax.set(xticks=[0, 1], xticklabels=["Dengeli doğruluk", "F1"], ylim=(0, 1.12), title="B1: aynı GT çekirdekleri"); ax.grid(axis="x", visible=False)
    ax.legend(handles=[Patch(color=c, label=k if k != "GT" else "GT maskesi") for k, c in col.items()], ncol=3, fontsize=6, loc="upper center", bbox_to_anchor=(.5, -.12))
    c = pd.read_csv(R / "bonus" / "b2_agreement.csv").iloc[0]
    ax = axes[1]
    for y, (k, n, cc) in enumerate((("both_wrong", "İkisi de yanlış", "#9a9a9a"), ("only_B", "Yalnız B doğru", M["B"]), ("only_A", "Yalnız A doğru", M["A"]), ("both_correct", "İkisi de doğru", "#0aac23"))):
        ax.barh(y, c[k], height=.55, color=cc); ax.text(c[k], y, f" {int(c[k])}", va="center", fontsize=7)
    ax.set(yticks=range(4), title=f"B2: ortak çekirdekler (n={int(c.n_scored)})", xlim=(0, c.n_scored * 1.15)); ax.set_yticklabels(["İkisi de yanlış", "Yalnız B doğru", "Yalnız A doğru", "İkisi de doğru"], fontsize=6.8)
    ax.grid(axis="y", visible=False)
    b = pd.read_csv(R / "bonus" / "b3_background.csv"); b = b[b.split == "test"].reset_index(drop=True)
    ax = axes[2]
    for i, r in enumerate(b.itertuples()):
        ax.barh(len(b) - 1 - i, r.balanced_accuracy, height=.55, color="#257de0" if "D13" not in r.input else "#b9b9b9"); ax.text(r.balanced_accuracy, len(b) - 1 - i, f" {r.balanced_accuracy:.2f}", va="center", fontsize=6.5)
    ax.set(yticks=range(len(b) - 1, -1, -1), title="B3: kare girdileri, test BA", xlim=(0, 1.15)); ax.set_yticklabels(b.input, fontsize=6.3); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "bonuses")


# ================================================================== log ve trace
def log_runs():
    d = pd.read_csv(config.LOGS_DIR / "runs_index.csv", parse_dates=["started_at"])
    d = d[d.status == "ok"].drop_duplicates("stage", keep="last").sort_values("started_at")
    fig, ax = plt.subplots(figsize=(viz.COL, 0.24 * len(d) + .5))
    y = np.arange(len(d))[::-1]
    ax.barh(y, d.duration_s, height=.55, color="#338ced")
    for yy, r in zip(y, d.itertuples()):
        ax.text(r.duration_s * 1.12, yy, f"{r.duration_s:.0f} s, {r.n_traces} iz", va="center", fontsize=6)
    ax.set_xscale("log"); ax.set(yticks=y, xlabel="Koşu süresi (s, log ölçek)", xlim=(max(.5, d.duration_s.min() * .6), d.duration_s.max() * 12)); ax.set_yticklabels(d.stage, fontsize=6.5)
    ax.grid(axis="y", visible=False)
    viz.save(fig, config.CHARTS, "log_runs")


def trace_timing():
    d = rd("results/segmentation/objects.csv")
    fig, axes = plt.subplots(1, 2, figsize=(viz.TWOCOL, 1.9))
    x = d.frame + d.sequence.map({"01": 0, "02": 95})
    for m in "AB":
        q = d.method == m
        axes[0].scatter(x[q], d.ms_total[q], s=5, color=M[m], lw=0, label=viz.METHOD_NAME[m])
        axes[1].scatter(d.fg_raw[q] * 100, d.fg_post[q] * 100, s=6, color=M[m], lw=0, alpha=.7)
    axes[0].set(xticks=[45, 140], xticklabels=["Sekans 01 kareleri", "Sekans 02 kareleri"], ylabel="ms/kare", title="Kare başına toplam işlem süresi", ylim=(0, None))
    lim = [0, max(d.fg_raw.max(), d.fg_post.max()) * 105]
    axes[1].plot(lim, lim, color=viz.MUTED, lw=1, ls=(0, (5, 3)))
    axes[1].set(xlabel="Son işlem öncesi ön plan (%)", ylabel="Sonrası (%)", title="Son işlemin ön plana etkisi")
    axes[0].legend(markerscale=2)
    fig.tight_layout()
    viz.save(fig, config.CHARTS, "trace_timing")


def dashboard():
    """Etkileşimli log paneli (tek HTML)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    runs = pd.read_csv(config.LOGS_DIR / "runs_index.csv", parse_dates=["started_at"])
    mt, sg = pd.read_csv(ROOT / "metrics.csv"), rd("segmentation.csv")
    tr = pd.read_csv(ROOT / "training.csv")
    fig = make_subplots(2, 2, subplot_titles=("Koşular (süre, s)", "U-Net Dice", "Kare başına ST Dice (test)", "Dengeli doğruluk (test)"), vertical_spacing=.14)
    ok = runs.status == "ok"
    fig.add_bar(x=runs.run_id, y=runs.duration_s, marker_color=np.where(ok, "#338ced", "#dc3c3d"), customdata=runs[["status", "n_events", "n_traces", "git_commit"]],
                hovertemplate="%{x}<br>%{y:.1f} s<br>durum %{customdata[0]}, olay %{customdata[1]}, iz %{customdata[2]}<br>commit %{customdata[3]}<extra></extra>", showlegend=False, row=1, col=1)
    for k, n, c in (("train_dice", "Eğitim", "#257de0"), ("val_dice", "Doğrulama", "#f47230")):
        fig.add_scatter(x=tr.epoch, y=tr[k], name=n, line_color=c, row=1, col=2)
    for m in "AB":
        q = sg[(sg.method == m) & (sg.split == "test")]
        fig.add_scatter(x=q.sequence + "/" + q.frame.astype(str).str.zfill(3), y=q.dice_st, mode="lines+markers", name=viz.METHOD_NAME[m], line_color=M[m], row=2, col=1)
        q = mt[(mt.method == m) & (mt.split == "test")]
        fig.add_bar(x=q.experiment, y=q.balanced_accuracy, name=viz.METHOD_NAME[m], marker_color=M[m], showlegend=False, row=2, col=2)
    fig.update_layout(template="plotly_white", height=860, font_family="Segoe UI, sans-serif", title="Final projesi: log ve sonuç paneli", bargap=.25)
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.write_html(config.CHARTS / "dashboard.html", include_plotlyjs="cdn")


# ================================================================== şemalar
NAVY, TEAL, PALE, PALET = "#143350", "#006a70", "#eaf0fb", "#e6f3f2"


def box(ax, x, y, w, h, text, fc, tc="white", fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06", lw=0, fc=fc))
    ax.text(x, y, text, ha="center", va="center", color=tc, fontsize=fs, fontweight="semibold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color="#5b7186", **k):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=8, **k))


def canvas(w, h, W, H):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(0, W), ylim=(0, H)); ax.axis("off")
    return fig, ax


def flow():
    c = config.load(); a, b = c["method_A"], c["method_B"]
    ra, pa, pb = a["raw"], a["post"], b["post"]
    pp = lambda p: f"Açma r={p['open_radius']}, delik doldurma\n" + (f"watershed (uzaklık {p['min_distance']})" if p["min_distance"] else "bağlı bileşen (8 komşu)") + f", alan ≥ {p['min_area']}"  # noqa: E731
    gx = f"Gauss {ra['gauss_ksize']}×{ra['gauss_ksize']}" if ra["gauss_ksize"] else "filtre yok"
    L = ["A  /  Klasik yöntem (vize)", f"Histogram eşitleme (256 kutu)\n{gx}", f"Adaptif Gauss eşik\nblok {ra['block_size']}, c = {ra['c']}", pp(pa)]
    Rr = ["B  /  U-Net", f"Ortak ölçekleme [{c['intensity_range']['lo']}, {c['intensity_range']['hi']}]\n16 yama, 256 × 256", "Tahmin, olasılık ≥ 0.50\ntam kareye birleştirme", pp(pb)]
    common = ["24 öznitelik + çekirdek içi normalize doku", "Geliştirmede Fisher, Spearman ve z-puanı"]
    fig, ax = canvas(viz.TWOCOL, 4.3, 10, 6.4)
    box(ax, 5, 6.1, 9.4, .46, "Sekans 01 ve 02  •  ortak zaman blokları (98 geliştirme, 32 doğrulama, 34 test)  •  ham kareler", NAVY, bold=True)
    for x, t, dark, pale, tc in ((2.6, L, NAVY, PALE, NAVY), (7.4, Rr, TEAL, PALET, TEAL)):
        ys = [5.3, 4.5, 3.7, 2.9]
        arrow(ax, x, 5.87, x, 5.53)
        for i, (y, s) in enumerate(zip(ys, t)):
            box(ax, x, y, 4.5, .46 if i == 0 else .58, s, dark if i == 0 else pale, "white" if i == 0 else tc, bold=i == 0)
            if i:
                arrow(ax, x, ys[i - 1] - (.23 if i == 1 else .29), x, y + .29)
        for y, s, y0 in ((2.2, common[0], 2.61), (1.6, common[1], 1.98)):
            box(ax, x, y, 4.5, .42, s, pale, tc); arrow(ax, x, y0, x, y + .21)
        for dx, s in ((-1.15, "Çekirdek\nD01–D11, D15"), (1.15, "Kare\nD12–D14, D16")):
            box(ax, x + dx, .82, 2.15, .52, s, dark, bold=True); arrow(ax, x + dx, 1.39, x + dx, 1.08)
            arrow(ax, x + dx, .56, x + dx, .40)
    box(ax, 5, .18, 9.4, .42, "A ve B karşılaştırması: maske kalitesi, sayım hatası, süre ve sekans tahmini", NAVY, bold=True)
    viz.save(fig, config.DIAGRAMS, "flow")


def unet_diagram():
    fig, ax = canvas(viz.COL, 2.75, 10, 8)
    sz = [(256, 16), (128, 32), (64, 64), (32, 128)]
    for i, (s, ch) in enumerate(sz):
        y = 7.0 - i * 1.5
        box(ax, 2.2, y, 3.9, .95, f"{s} × {s} × {ch}", PALE, NAVY, 6.8); box(ax, 7.8, y, 3.9, .95, f"{s} × {s} × {ch}", PALET, TEAL, 6.8)
        arrow(ax, 4.2, y, 5.8, y, "#c2571f")
        if i:
            arrow(ax, 2.2, y + 1.02, 2.2, y + .49); arrow(ax, 7.8, y + .49, 7.8, y + 1.02)
    ax.text(5, 7.25, "atlama", ha="center", fontsize=6, color="#c2571f")
    box(ax, 5, .75, 4.2, .95, "Darboğaz 16 × 16 × 256", NAVY, fs=6.8, bold=True)
    arrow(ax, 2.2, 2.0, 2.9, .95, connectionstyle="angle,angleA=-90,angleB=180"); arrow(ax, 7.1, .75, 7.8, 2.0, connectionstyle="angle,angleA=0,angleB=90")
    ax.text(2.2, 7.65, "Kodlayıcı", ha="center", fontsize=7, fontweight="semibold", color=NAVY); ax.text(7.8, 7.65, "Çözücü → 1 logit", ha="center", fontsize=7, fontweight="semibold", color=TEAL)
    viz.save(fig, config.DIAGRAMS, "unet")


def protocol():
    fig, ax = canvas(viz.TWOCOL, 1.25, 14, 2.4)
    st = [("Bölünme\nsplit.csv", PALE, NAVY), ("Görsel tahmin\n(insan, kör)", PALE, NAVY), ("U-Net eğitimi\ngeliştirme", PALET, TEAL), ("Ayar ve D12\ndoğrulama", PALET, TEAL),
          ("1. commit\ntahmin ve ayar", NAVY, "white"), ("2. commit\ntest ölçütleri", TEAL, "white")]
    for i, (t, fc, tc) in enumerate(st):
        x = 1.15 + i * 2.34
        box(ax, x, 1.35, 1.98, 1.1, t, fc, tc, 6.8, bold=i > 3)
        if i:
            arrow(ax, x - 1.35, 1.35, x - .99, 1.35)
    x = 1.15 + 4.5 * 2.34
    ax.plot([x, x], [.35, 2.3], color="#ec4647", lw=1.3, ls=(0, (4, 3)))
    ax.text(x + 1.9, .1, "SHA-256 kilidi: test ölçütleri bu noktadan önce hesaplanmaz", ha="right", fontsize=6.6, color=viz.INK)
    viz.save(fig, config.DIAGRAMS, "protocol")


ALL = [split_timeline, frame_intensity, track_overlap, training_curves, tuning, counts_timeline, dice_frames, error_types, timing, distributions,
       scatter_pair, correlation, ranking, fisher_bars, glcm_settings, experiments, confusions, d15_comparison, votes, dimension, preprocessing,
       boundary, visual_guess, bonuses, trace_timing, log_runs, dashboard, flow, unet_diagram, protocol]

if __name__ == "__main__":
    viz.style()
    pick = set(sys.argv[1:])
    with RunLogger("s09_charts", params={"only": sorted(pick)}) as run:
        for fn in ALL:
            if not pick or fn.__name__ in pick:
                fn()
                run.info(f"şekil: {fn.__name__}")
                run.event("figure", name=fn.__name__)
