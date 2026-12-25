"""Klasik görüntü işleme operatörleri.

Durum modeli: pipeline üç tür veri taşır:
    image  : float32, [0, 1] aralığında gri görüntü
    mask   : bool ikili maske (ön plan = hücre)
    labels : int32 etiket görüntüsü (0 = arka plan)

Her operatör ``OPS`` kayıt defterinde ``(kind, girdi, çıktı, fonksiyon)`` olarak tanımlıdır.
Yalnız OpenCV, NumPy, SciPy ve scikit-image'in klasik algoritmaları kullanılır.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import exposure, filters, measure, morphology, segmentation
from skimage.feature import peak_local_max


@dataclass(frozen=True)
class Op:
    name: str
    kind: str      # input | intensity | filter | segmentation | morphology | splitting | count
    src: str       # image | mask | labels
    dst: str
    fn: Callable
    label_tr: str  # Türkçe kısa ad (tablolar/şekiller)


OPS: dict[str, Op] = {}


def register(name, kind, src, dst, label_tr):
    def deco(fn):
        OPS[name] = Op(name, kind, src, dst, fn, label_tr)
        return fn
    return deco


def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0).astype(np.float32)


# ----------------------------------------------------------------------------
# Giriş
# ----------------------------------------------------------------------------
@register("to_float", "input", "image", "image", "Gri okuma")
def to_float(img: np.ndarray) -> np.ndarray:
    """uint8 gri görüntüyü [0,1] float32'ye dönüştürür (bilgi kaybı yok)."""
    if img.dtype == np.uint8:
        return (img.astype(np.float32) / 255.0)
    if img.dtype == np.uint16:
        return (img.astype(np.float32) / 65535.0)
    return img.astype(np.float32)


# ----------------------------------------------------------------------------
# Yoğunluk dönüşümleri (§6)
# ----------------------------------------------------------------------------
@register("identity", "intensity", "image", "image", "Yok (orijinal)")
def identity(img):
    return img


@register("contrast_stretch", "intensity", "image", "image", "Kontrast germe")
def contrast_stretch(img, p_low: float = 1.0, p_high: float = 99.5):
    """Doğrusal germe: [p_low, p_high] persentilleri [0,1]'e eşlenir (görüntüye özgü, otomatik)."""
    lo, hi = np.percentile(img, [p_low, p_high])
    if hi <= lo:
        return img
    return _clip01((img - lo) / (hi - lo))


@register("hist_equalize", "intensity", "image", "image", "Histogram eşitleme")
def hist_equalize(img, nbins: int = 256):
    return exposure.equalize_hist(img, nbins=nbins).astype(np.float32)


@register("clahe", "intensity", "image", "image", "CLAHE")
def clahe(img, clip_limit: float = 0.01, kernel_size: int = 128, nbins: int = 256):
    return exposure.equalize_adapthist(img, kernel_size=kernel_size, clip_limit=clip_limit,
                                       nbins=nbins).astype(np.float32)


_HM_REFERENCE: dict = {}


def set_hist_match_reference(key: str, ref_img: np.ndarray) -> None:
    """Histogram eşleme referansı (yalnız geliştirme kümesinden bir kare) önbelleğe alınır."""
    _HM_REFERENCE[key] = to_float(ref_img)


@register("hist_match", "intensity", "image", "image", "Histogram eşleme")
def hist_match(img, reference: str):
    if reference not in _HM_REFERENCE:
        raise KeyError(f"Histogram eşleme referansı yüklenmedi: {reference}")
    return exposure.match_histograms(img, _HM_REFERENCE[reference]).astype(np.float32)


@register("gamma", "intensity", "image", "image", "Gamma")
def gamma(img, gamma: float = 0.5, normalize: bool = True):
    """Güç yasası dönüşümü; önce [0, p99.9] normalizasyonu yapılabilir."""
    x = img
    if normalize:
        hi = np.percentile(x, 99.9)
        x = _clip01(x / hi) if hi > 0 else x
    return np.power(x, gamma).astype(np.float32)


@register("log_transform", "intensity", "image", "image", "Log dönüşümü")
def log_transform(img):
    x = np.log1p(img * 255.0) / np.log(256.0)
    return x.astype(np.float32)


# ----------------------------------------------------------------------------
# Uzamsal filtreler (§7)
# ----------------------------------------------------------------------------
@register("no_filter", "filter", "image", "image", "Yok")
def no_filter(img):
    return img


@register("gaussian", "filter", "image", "image", "Gauss")
def gaussian(img, ksize: int = 5, sigma: float = 0.0):
    """cv2.GaussianBlur; sigma=0 ise sigma kernel boyutundan türetilir: 0.3((k-1)/2-1)+0.8."""
    return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, borderType=cv2.BORDER_REFLECT)


@register("median", "filter", "image", "image", "Medyan")
def median(img, ksize: int = 5):
    if ksize <= 5:
        return cv2.medianBlur(img.astype(np.float32), ksize)
    u8 = np.round(_clip01(img) * 255).astype(np.uint8)
    return cv2.medianBlur(u8, ksize).astype(np.float32) / 255.0


@register("bilateral", "filter", "image", "image", "Bilateral")
def bilateral(img, d: int = 9, sigma_color: float = 0.1, sigma_space: float = 5.0):
    return cv2.bilateralFilter(img.astype(np.float32), d, sigma_color, sigma_space)


LAPLACIAN_SHARPEN_KERNEL = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)


@register("laplacian_sharpen", "filter", "image", "image", "Laplace keskinleştirme")
def laplacian_sharpen(img, alpha: float = 1.0):
    """Konvolüsyon tabanlı keskinleştirme: f - alpha * ∇²f (alpha=1 için 3x3 [0,-1,0;-1,5,-1;0,-1,0])."""
    k = np.array([[0, -alpha, 0], [-alpha, 1 + 4 * alpha, -alpha], [0, -alpha, 0]], dtype=np.float32)
    return _clip01(cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT))


@register("unsharp_mask", "filter", "image", "image", "Unsharp mask")
def unsharp_mask(img, ksize: int = 9, amount: float = 1.0, pre_ksize: int = 0):
    """f + amount (f - G_k * f). İsteğe bağlı önce ``pre_ksize`` Gauss ile gürültü bastırma."""
    x = cv2.GaussianBlur(img, (pre_ksize, pre_ksize), 0) if pre_ksize else img
    blur = cv2.GaussianBlur(x, (ksize, ksize), 0)
    return _clip01(x + amount * (x - blur))


# ----------------------------------------------------------------------------
# Segmentasyon (§8) -> mask
# ----------------------------------------------------------------------------
@register("threshold_fixed", "segmentation", "image", "mask", "Sabit eşik")
def threshold_fixed(img, t: float = 0.1):
    return img > t


@register("threshold_otsu", "segmentation", "image", "mask", "Otsu")
def threshold_otsu(img, nbins: int = 256):
    return img > filters.threshold_otsu(img, nbins=nbins)


@register("threshold_triangle", "segmentation", "image", "mask", "Üçgen (Triangle)")
def threshold_triangle(img, nbins: int = 256):
    return img > filters.threshold_triangle(img, nbins=nbins)


@register("threshold_li", "segmentation", "image", "mask", "Li (min. çapraz entropi)")
def threshold_li(img):
    return img > filters.threshold_li(img)


@register("threshold_adaptive", "segmentation", "image", "mask", "Adaptif eşik")
def threshold_adaptive(img, block_size: int = 151, c: float = 0.02, method: str = "gaussian"):
    """Yerel eşik: T(x,y) = yerel (Gauss ağırlıklı / ortalama) ortalama + c."""
    t = filters.threshold_local(img, block_size=block_size, method=method, offset=-c)
    return img > t


def kmeans_1d_centers(img: np.ndarray, k: int, n_iter: int = 100) -> np.ndarray:
    """Histogram üzerinde deterministik 1-B k-means (Lloyd). Başlangıç: eşit aralıklı persentiller."""
    hist, edges = np.histogram(img, bins=256, range=(0.0, 1.0))
    centers_bins = (edges[:-1] + edges[1:]) / 2
    w = hist.astype(np.float64)
    c = np.percentile(img, np.linspace(5, 99.5, k)).astype(np.float64)
    for _ in range(n_iter):
        assign = np.argmin(np.abs(centers_bins[:, None] - c[None, :]), axis=1)
        new = np.array([np.average(centers_bins[assign == j], weights=w[assign == j])
                        if w[assign == j].sum() > 0 else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return np.sort(c)


@register("kmeans", "segmentation", "image", "mask", "K-means")
def kmeans(img, k: int = 3, fg_clusters: int = 2):
    """Yoğunluk uzayında k-means; en parlak ``fg_clusters`` küme ön plan kabul edilir."""
    c = kmeans_1d_centers(img, k)
    # ön plan sınırı: arka plan kümesi ile ilk ön plan kümesinin orta noktası
    t = (c[k - fg_clusters - 1] + c[k - fg_clusters]) / 2.0
    return img > t


# ----------------------------------------------------------------------------
# Morfoloji (§9) mask -> mask
# ----------------------------------------------------------------------------
@lru_cache(maxsize=64)
def structuring_element(radius: int, shape: str = "disk") -> np.ndarray:
    if shape == "disk":
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1, 2 * radius + 1))


def _morph(mask, op, radius, shape):
    out = cv2.morphologyEx(mask.astype(np.uint8), op, structuring_element(radius, shape))
    return out.astype(bool)


@register("erosion", "morphology", "mask", "mask", "Erozyon")
def erosion(mask, radius: int = 3, shape: str = "disk"):
    return _morph(mask, cv2.MORPH_ERODE, radius, shape)


@register("dilation", "morphology", "mask", "mask", "Genişleme")
def dilation(mask, radius: int = 3, shape: str = "disk"):
    return _morph(mask, cv2.MORPH_DILATE, radius, shape)


@register("opening", "morphology", "mask", "mask", "Açma")
def opening(mask, radius: int = 3, shape: str = "disk"):
    return _morph(mask, cv2.MORPH_OPEN, radius, shape)


@register("closing", "morphology", "mask", "mask", "Kapama")
def closing(mask, radius: int = 3, shape: str = "disk"):
    return _morph(mask, cv2.MORPH_CLOSE, radius, shape)


@register("fill_holes", "morphology", "mask", "mask", "Delik doldurma")
def fill_holes(mask):
    return ndi.binary_fill_holes(mask)


@register("remove_small", "morphology", "mask", "mask", "Küçük nesne silme")
def remove_small(mask, min_area: int = 200):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    areas = np.bincount(lab.ravel())
    keep = areas >= min_area
    keep[0] = False
    return keep[lab]


# ----------------------------------------------------------------------------
# Temas eden hücrelerin ayrılması (§9) mask -> labels
# ----------------------------------------------------------------------------
@register("label", "splitting", "mask", "labels", "Bağlı bileşen (8-komşu)")
def label(mask):
    return measure.label(mask, connectivity=2).astype(np.int32)


@register("watershed_split", "splitting", "mask", "labels", "Mesafe dönüşümü + watershed")
def watershed_split(mask, min_distance: int = 15, smooth_sigma: float = 2.0, compactness: float = 0.0):
    """Öklid mesafe dönüşümünün yerel maksimumları işaretçi olarak alınır; -D üzerinde watershed."""
    if not mask.any():
        return np.zeros(mask.shape, np.int32)
    dist = ndi.distance_transform_edt(mask)
    if smooth_sigma > 0:
        dist = ndi.gaussian_filter(dist, smooth_sigma)
    cc = measure.label(mask, connectivity=2)
    peaks = peak_local_max(dist, min_distance=min_distance, labels=cc, exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    # işaretçisi olmayan bileşenleri koru
    missing = np.setdiff1d(np.unique(cc[cc > 0]), np.unique(cc[markers > 0]))
    nxt = len(peaks) + 1
    for m in missing:
        ys, xs = np.nonzero(cc == m)
        markers[ys[len(ys) // 2], xs[len(xs) // 2]] = nxt
        nxt += 1
    return segmentation.watershed(-dist, markers, mask=mask, compactness=compactness).astype(np.int32)


@register("hmax_watershed", "splitting", "mask", "labels", "h-maksima watershed")
def hmax_watershed(mask, h: float = 2.0, smooth_sigma: float = 2.0):
    """İşaretçiler: mesafe haritasının h-maksimumları (h yüksekliğinden küçük tepeler bastırılır)."""
    if not mask.any():
        return np.zeros(mask.shape, np.int32)
    dist = ndi.distance_transform_edt(mask)
    if smooth_sigma > 0:
        dist = ndi.gaussian_filter(dist, smooth_sigma)
    markers = measure.label(morphology.h_maxima(dist, h), connectivity=2)
    return segmentation.watershed(-dist, markers, mask=mask).astype(np.int32)


# ----------------------------------------------------------------------------
# Sayım labels -> labels (filtrelenmiş)
# ----------------------------------------------------------------------------
@register("count", "count", "labels", "labels", "Sayım (min. alan)")
def count(labels, min_area: int = 0):
    """``min_area`` pikselden küçük nesneleri atar ve etiketleri ardışık yeniden numaralar."""
    if min_area > 0 and labels.max() > 0:
        areas = np.bincount(labels.ravel())
        small = np.nonzero(areas < min_area)[0]
        small = small[small != 0]
        if small.size:
            labels = labels.copy()
            labels[np.isin(labels, small)] = 0
    relab, _, _ = segmentation.relabel_sequential(labels)
    return relab.astype(np.int32)
