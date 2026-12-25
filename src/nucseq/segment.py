"""İki segmentasyon yönteminin son işlemi, nesne kaydı ve segmentasyon ölçütleri.

A yönteminin ham maskesi vizedeki operatörlerle (``ops``), B yönteminin ham maskesi U-Net ile üretilir.
Son işlem iki yöntemde aynı fonksiyondur; yalnız parametreleri doğrulamada ayrı seçilir.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import ops


# ----------------------------------------------------------------- A: ham maske
def raw_mask_a(img: np.ndarray, p: dict) -> np.ndarray:
    """Vize hattının segmentasyon aşaması: HE → (isteğe bağlı Gauss) → adaptif Gauss eşik."""
    x = ops.hist_equalize(ops.to_float(img), nbins=p["he_bins"])
    if p["gauss_ksize"]:
        x = ops.gaussian(x, ksize=p["gauss_ksize"])
    return ops.threshold_adaptive(x, block_size=p["block_size"], c=p["c"], method="gaussian")


# ----------------------------------------------------------------- ortak son işlem
def postprocess(mask: np.ndarray, p: dict) -> np.ndarray:
    """Açma → delik doldurma → (watershed | bağlı bileşen) → en küçük alan. Dönüş: ardışık etiketler."""
    m = mask.astype(bool)
    if p["open_radius"]:
        m = ops.opening(m, radius=p["open_radius"])
    m = ops.fill_holes(m)
    if p["min_distance"]:
        lab = ops.watershed_split(m, min_distance=p["min_distance"], smooth_sigma=p["smooth_sigma"])
    else:
        lab = ops.label(m)
    return ops.count(lab, min_area=p["min_area"])


def touches_border(lab: np.ndarray) -> set[int]:
    edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    return set(np.unique(edge[edge > 0]).tolist())


# ----------------------------------------------------------------- ölçütler
def ratio(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


def pixel_metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    p, r = pred > 0, ref > 0
    tp, fp, fn = int((p & r).sum()), int((p & ~r).sum()), int((~p & r).sum())
    return dict(dice=ratio(2 * tp, 2 * tp + fp + fn), iou=ratio(tp, tp + fp + fn),
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn))


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Kesişim tablosu: satır a etiketi, sütun b etiketi (0 = arka plan)."""
    na, nb = int(a.max()) + 1, int(b.max()) + 1
    return np.bincount(a.ravel().astype(np.int64) * nb + b.ravel(), minlength=na * nb).reshape(na, nb)


def marker_match(pred: np.ndarray, tra: np.ndarray) -> dict:
    """Nesne–TRA işareti eşleşmesi. İşaretin yarısından fazlasını örten nesne o işareti saptamıştır.

    Bir nesne birden çok işareti örtüyorsa (birleşme) yalnız bir doğru pozitif sayılır.
    """
    t = overlap(tra, pred)
    ids = np.nonzero(t.sum(1))[0]
    ids = ids[ids > 0]
    assign = {}
    for i in ids:
        j = int(np.argmax(t[i, 1:]) + 1) if t.shape[1] > 1 else 0
        assign[int(i)] = j if j and t[i, j] > 0.5 * t[i].sum() else 0
    hit = [j for j in assign.values() if j]
    n_pred = int(pred.max())
    tp = len(set(hit))
    touched = {j for j in range(1, n_pred + 1) if t[1:, j].sum() > 0}
    return dict(n_pred=n_pred, n_ref=len(ids), tp=tp, merged=len(hit) - tp, missed=len(ids) - len(hit),
                split=len(touched - set(hit)), spurious=n_pred - len(touched | set(hit)),
                f1=ratio(2 * tp, n_pred + len(ids)), assign=assign)


def iou_match(pred: np.ndarray, gt: np.ndarray, thr: float = 0.5) -> list[tuple[int, int, float]]:
    """IoU ≥ thr çiftlerini en yüksek IoU'dan başlayarak bire bir atar: (gt kimliği, nesne, IoU)."""
    t = overlap(gt, pred)
    ag, ap = t.sum(1), t.sum(0)
    pairs = []
    for g, p in zip(*np.nonzero(t)):
        if g and p:
            iou = t[g, p] / (ag[g] + ap[p] - t[g, p])
            if iou >= thr:
                pairs.append((float(iou), int(g), int(p)))
    used_g, used_p, out = set(), set(), []
    for iou, g, p in sorted(pairs, key=lambda v: (-v[0], v[1], v[2])):
        if g not in used_g and p not in used_p:
            used_g.add(g); used_p.add(p); out.append((g, p, iou))
    return out


def best_iou(pred: np.ndarray, gt: np.ndarray) -> dict[int, float]:
    """Her GT nesnesi için en iyi IoU (kısmi anotasyonda nesne düzeyi başarı)."""
    t = overlap(gt, pred)
    ag, ap = t.sum(1), t.sum(0)
    out = {}
    for g in np.nonzero(ag)[0]:
        if g:
            iou = t[g, 1:] / (ag[g] + ap[1:] - t[g, 1:]) if t.shape[1] > 1 else np.zeros(1)
            out[int(g)] = float(iou.max())
    return out


def count_summary(err: np.ndarray) -> dict:
    e = np.asarray(err, float)
    if e.size == 0:
        return dict(mae=np.nan, rmse=np.nan, bias=np.nan, exact=np.nan)
    return dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()),
                exact=float((e == 0).mean()))


def background(union: np.ndarray, radius: int = 3) -> np.ndarray:
    """A ve B maskelerinin birleşimi diskle genişletilir, tersi alınır (B3 bonusu)."""
    from skimage.morphology import disk
    return ~ndi.binary_dilation(union, structure=disk(radius))
