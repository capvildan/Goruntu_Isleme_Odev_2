"""Çekirdek başına 24 öznitelik ve çekirdek içi normalize doku (yönerge s.5, 6, 18)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import stats
from skimage import measure

INTENSITY = ["int_mean", "int_median", "int_std", "int_min", "int_max", "int_skew", "int_kurt", "int_entropy"]
SHAPE = ["shp_area", "shp_perimeter", "shp_circularity", "shp_eccentricity", "shp_solidity", "shp_major",
         "shp_minor", "shp_axis_ratio"]
TEXTURE = ["tex_contrast", "tex_dissimilarity", "tex_homogeneity", "tex_energy", "tex_asm", "tex_correlation",
           "tex_entropy", "tex_max_prob"]
FEATURES = INTENSITY + SHAPE + TEXTURE
NORM_TEXTURE = ["n" + t for t in TEXTURE]
FAMILY = {**{f: "yoğunluk" for f in INTENSITY}, **{f: "şekil" for f in SHAPE}, **{f: "doku" for f in TEXTURE},
          **{f: "doku" for f in NORM_TEXTURE}}
NAMES = dict(zip(FEATURES, ["Ortalama", "Medyan", "Standart sapma", "Minimum", "Maksimum", "Çarpıklık", "Basıklık",
                            "Entropi", "Alan", "Çevre", "Dairesellik", "Dış merkezlik", "Doluluk", "Büyük eksen",
                            "Küçük eksen", "Eksen oranı", "Kontrast", "Farklılık", "Homojenlik", "Enerji", "ASM",
                            "Korelasyon", "Ortak entropi", "En yüksek olasılık"]))
NAMES.update({"n" + t: "Norm. " + NAMES[t].lower() for t in TEXTURE})
STAT_NAMES = {"mean": "ort.", "std": "ss", "median": "medyan"}

# (satır, sütun) adımı: 0°, 45°, 90°, 135°; d uzaklığı iki eksende de d piksel adımdır
DIRECTIONS = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}


def entropy_bits(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def intensity_features(v: np.ndarray, lo: float, hi: float, bins: int = 256) -> dict:
    """``v``: yalnız maske içindeki pikseller."""
    v = v.astype(np.float64)
    const = v.size == 0 or v.min() == v.max()
    h, _ = np.histogram(np.clip(v, lo, hi), bins=bins, range=(lo, hi))
    return dict(zip(INTENSITY, [
        v.mean(), np.median(v), v.std(ddof=0), v.min(), v.max(),
        float(stats.skew(v, bias=False)) if v.size > 2 and not const else np.nan,
        float(stats.kurtosis(v, fisher=True, bias=False)) if v.size > 3 and not const else np.nan,
        entropy_bits(h / h.sum())]))


def shape_features(r) -> dict:
    """``r``: skimage RegionProperties. Sıfır paydada NA."""
    a, p, mj, mn = float(r.area), float(r.perimeter), float(r.axis_major_length), float(r.axis_minor_length)
    return dict(zip(SHAPE, [a, p, 4 * np.pi * a / p ** 2 if p > 0 else np.nan, float(r.eccentricity),
                            float(r.solidity), mj, mn, mj / mn if mn > 0 else np.nan]))


def quantize(x: np.ndarray, lo: float, hi: float, levels: int) -> np.ndarray:
    u = np.clip((x.astype(np.float64) - lo) / (hi - lo), 0, 1)
    return np.minimum(levels - 1, np.floor(levels * u)).astype(np.int64)


def glcm(q: np.ndarray, mask: np.ndarray, step: tuple[int, int], levels: int) -> np.ndarray | None:
    """Yalnız iki ucu da maske içinde olan çiftlerden simetrik, toplamı 1 olan GLCM."""
    dr, dc = step
    h, w = q.shape
    r0, r1, c0, c1 = max(0, -dr), min(h, h - dr), max(0, -dc), min(w, w - dc)
    if r1 <= r0 or c1 <= c0:
        return None
    a, b = np.s_[r0:r1, c0:c1], np.s_[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    ok = mask[a] & mask[b]
    if not ok.any():
        return None
    g = np.bincount(q[a][ok] * levels + q[b][ok], minlength=levels ** 2).reshape(levels, levels).astype(np.float64)
    g = g + g.T
    return g / g.sum()


def glcm_props(p: np.ndarray) -> np.ndarray:
    n = p.shape[0]
    i, j = np.indices((n, n))
    diff = i - j
    asm = (p ** 2).sum()
    mu = (i * p).sum()                       # simetrik matriste satır ve sütun ortalaması eşittir
    var = ((i - mu) ** 2 * p).sum()
    corr = ((i - mu) * (j - mu) * p).sum() / var if var > 1e-15 else np.nan
    return np.array([(p * diff ** 2).sum(), (p * np.abs(diff)).sum(), (p / (1.0 + diff ** 2)).sum(),
                     np.sqrt(asm), asm, corr, entropy_bits(p), p.max()])


def texture_features(q: np.ndarray, mask: np.ndarray, levels: int, distance: int) -> tuple[np.ndarray, int]:
    """Dört yönün geçerli ölçülerinin eşit ağırlıklı ortalaması ve geçerli yön sayısı."""
    rows = []
    for dr, dc in DIRECTIONS.values():
        g = glcm(q, mask, (dr * distance, dc * distance), levels)
        if g is not None:
            rows.append(glcm_props(g))
    if not rows:
        return np.full(8, np.nan), 0
    m = np.array(rows)
    valid = ~np.isnan(m)
    s = np.where(valid, m, 0).sum(0)
    n = valid.sum(0)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan), len(rows)


def object_features(img: np.ndarray, labels: np.ndarray, lo: float, hi: float, levels: int = 32,
                    distance: int = 1, bins: int = 256, with_norm: bool = True) -> list[dict]:
    """Etiketli her nesne için kimlik alanları + 24 öznitelik (+ 8 normalize doku)."""
    rows = []
    for r in measure.regionprops(labels):
        sl, m = r.slice, r.image
        x = img[sl].astype(np.float64)
        v = x[m]
        rec = dict(object_id=int(r.label), bbox_r0=r.bbox[0], bbox_c0=r.bbox[1], bbox_r1=r.bbox[2], bbox_c1=r.bbox[3])
        rec.update(intensity_features(v, lo, hi, bins))
        rec.update(shape_features(r))
        tex, nd = texture_features(quantize(x, lo, hi, levels), m, levels, distance)
        rec.update(zip(TEXTURE, tex))
        rec["glcm_directions"] = nd
        if with_norm:
            a, b = v.min(), v.max()
            t = texture_features(quantize(x, a, b, levels), m, levels, distance)[0] if b > a else np.full(8, np.nan)
            rec.update(zip(NORM_TEXTURE, t))
            rec["norm_m"], rec["norm_M"] = a, b
        rows.append(rec)
    return rows


# ----------------------------------------------------------------- D07 ön işleme sürümleri (s.6)
def preprocess_version(img: np.ndarray, version: str) -> tuple[np.ndarray, bool]:
    """``minmax`` veya ``clahe`` sürümü; ikinci dönüş kare sabitse True."""
    x = img.astype(np.float64)
    a, b = x.min(), x.max()
    const = bool(a == b)
    u = np.zeros_like(x) if const else (x - a) / (b - a)
    if version == "minmax":
        return u, const
    if version == "clahe":
        u8 = np.rint(u * 255).astype(np.uint8)
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8) / 255.0, const
    raise ValueError(version)


# ----------------------------------------------------------------- kare özetleri (D13)
def frame_columns(cols: list[str] = FEATURES) -> list[str]:
    return [f"{c}__{s}" for c in cols for s in ("mean", "std", "median")]


def frame_summary(x: np.ndarray, cols: list[str] = FEATURES) -> dict:
    """n × 24 matrisin sütun başına ortalama, popülasyon ss ve medyanı (NA değerler atlanır)."""
    out = {}
    for k, c in enumerate(cols):
        v = x[:, k]
        v = v[np.isfinite(v)]
        out[f"{c}__mean"], out[f"{c}__std"], out[f"{c}__median"] = (
            (float(v.mean()), float(v.std(ddof=0)), float(np.median(v))) if v.size else (np.nan,) * 3)
    return out


def pretty(col: str) -> str:
    if "__" in col:
        c, s = col.split("__")
        return f"{NAMES[c]} ({STAT_NAMES[s]})"
    return NAMES[col]


def family(col: str) -> str:
    return FAMILY[col.split("__")[0]]
