"""Birim testleri: öznitelikler, seçim, karar kuralları, ölçütler."""
import numpy as np
import pandas as pd
import pytest
from nucseq import features as F
from nucseq import model as M
from nucseq import segment as S
from skimage.feature import graycomatrix, graycoprops

rng = np.random.default_rng(31027)


# ------------------------------------------------------------------ AC-4.1
@pytest.mark.parametrize("deg,angle", [(0, 0), (135, np.pi / 4), (90, np.pi / 2), (45, 3 * np.pi / 4)])
def test_glcm_vs_skimage(deg, angle):
    # skimage satır eksenini aşağı doğru sayar: onun 45°'si görüntüde (Haralick) 135°'dir
    q = rng.integers(0, 32, (40, 33))
    ours = F.glcm(q, np.ones(q.shape, bool), F.DIRECTIONS[deg], 32)
    ref = graycomatrix(q.astype(np.uint8), [1], [angle], 32, symmetric=True, normed=True)
    np.testing.assert_allclose(ours, ref[..., 0, 0], atol=1e-12)
    p = F.glcm_props(ours)
    for i, name in enumerate(["contrast", "dissimilarity", "homogeneity", "energy", "ASM", "correlation"]):
        assert p[i] == pytest.approx(graycoprops(ref, name)[0, 0], abs=1e-9)


def test_glcm_only_inside_pairs():
    q = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    m = np.array([[1, 1, 0], [0, 0, 0], [0, 0, 1]], bool)
    g = F.glcm(q, m, (0, 1), 9)
    assert g[0, 1] == g[1, 0] == 0.5 and g.sum() == 1
    assert F.glcm(q, m, (-1, 0), 9) is None


# ------------------------------------------------------------------ AC-4.2 / 4.3
def disk_scene():
    r, c = np.ogrid[:60, :60]
    lab = (((r - 30) ** 2 + (c - 28) ** 2) < 15 ** 2).astype(np.int32)
    return rng.integers(5, 200, (60, 60)).astype(np.uint8), lab


def test_mask_isolation():
    img, lab = disk_scene()
    other = np.where(lab > 0, img, 255).astype(np.uint8)
    a, b = F.object_features(img, lab, 0, 255)[0], F.object_features(other, lab, 0, 255)[0]
    for k in F.FEATURES + F.NORM_TEXTURE:
        assert a[k] == b[k], k


def test_constant_object():
    _, lab = disk_scene()
    f = F.object_features(np.full((60, 60), 7, np.uint8), lab, 0, 255)[0]
    assert all(np.isnan(f[k]) for k in ["tex_correlation", "int_skew", "int_kurt"] + F.NORM_TEXTURE)
    assert f["int_std"] == 0 and f["int_entropy"] == 0 and f["tex_max_prob"] == 1


def test_norm_texture_is_gain_offset_invariant():
    _, lab = disk_scene()
    img = rng.integers(0, 64, (60, 60)).astype(float)
    a, b = F.object_features(img, lab, 0, 255)[0], F.object_features(img * 3 + 11, lab, 0, 255)[0]
    for k in F.NORM_TEXTURE:
        assert a[k] == pytest.approx(b[k], rel=1e-9)


def test_quantize_rule():
    assert F.quantize(np.array([-5, 0, 255, 300, 127.5]), 0, 255, 32).tolist() == [0, 0, 31, 31, 16]


def test_entropy_uniform():
    v = np.repeat(np.arange(256), 3)
    assert F.intensity_features(v, 0, 255)["int_entropy"] == pytest.approx(8.0)


def test_frame_summary_single_object_std_zero():
    s = F.frame_summary(np.arange(24.0)[None])
    assert len(s) == 72 and all(s[k] == 0 for k in s if k.endswith("__std"))


def test_preprocess_versions():
    img = rng.integers(3, 90, (64, 64)).astype(np.uint8)
    u, const = F.preprocess_version(img, "minmax")
    assert u.min() == 0 and u.max() == 1 and not const
    c, _ = F.preprocess_version(img, "clahe")
    assert 0 <= c.min() and c.max() <= 1
    z, const = F.preprocess_version(np.full((64, 64), 9, np.uint8), "minmax")
    assert const and not z.any()


# ------------------------------------------------------------------ AC-5.1
def test_fisher_cohen_by_hand():
    a, b = np.array([1.0, 2, 3]), np.array([4.0, 6, 8])
    fisher, d = M.fisher_cohen(a, b)
    assert fisher == pytest.approx(16 / 5) and d == pytest.approx(4 / np.sqrt(2.5))


def test_selection_defers_correlated():
    n = 200
    y = np.repeat([0, 1], n // 2)
    a = y * 3 + rng.normal(size=n)
    df = pd.DataFrame(dict(class_id=y, a=a, a2=a * 2 + 1e-6 * rng.normal(size=n), b=y + rng.normal(size=n),
                           const=1.0, miss=np.nan))
    df.loc[0, "b"] = np.inf
    t = M.rank_features(df, ["a", "a2", "b", "const", "miss"]).set_index("feature")
    assert t.loc["b", "order"] == 2 and t.deferred.sum() == 1 and t.order.max() == 3
    assert t.loc["const", "status"] == "sabit" and t.loc["miss", "status"] == "tamamen eksik"
    assert t.loc["b", "n0"] == n // 2 - 1


# ------------------------------------------------------------------ AC-6.1: yönergenin dört örneği (s.19)
@pytest.mark.parametrize("n0,n1,d0,d1,expect", [(8, 5, 1, 1, 0), (4, 4, 3.10, 2.70, 1), (3, 3, 2.5, 2.5, 0), (0, 0, 0, 0, None)])
def test_vote_examples(n0, n1, d0, d1, expect):
    n = n0 + n1
    r = M.vote([0] * n0 + [1] * n1, [d0] * n, [d1] * n)
    assert r["pred"] == expect and (r["n0"], r["n1"]) == (n0, n1)
    assert (r["reason"] == "karar yok") == (expect is None)


def test_centroid_tie_is_class_zero():
    dev = pd.DataFrame(dict(class_id=[0, 0, 1, 1], x=[-2.0, -1, 1, 2]))
    nc = M.NearestCentroid.fit(dev, ["x"])
    assert nc.predict(pd.DataFrame(dict(x=[0.0, 0.1, np.nan]))).pred.tolist() == [0, 1, 0]


def test_threshold_direction():
    dev = pd.DataFrame(dict(class_id=[0, 0, 1, 1], x=[8.0, 10, 1, 3]))
    t = M.Threshold.fit(dev, "x")
    assert t.threshold == 5.5 and t.high_class == 0
    assert t.predict(pd.DataFrame(dict(x=[5.5, 5.0, 6]))).pred.tolist() == [0, 1, 0]


def test_metrics_no_decision():
    m = M.class_metrics([0, 0, 1, 1], [0, None, 1, None])
    assert m["accuracy"] == 0.5 and m["balanced_accuracy"] == 0.5 and m["coverage"] == 0.5
    assert m["precision"] == 1 and m["recall"] == 0.5 and m["c0_none"] == m["c1_none"] == 1
    assert np.isnan(M.class_metrics([0, 0], [0, 0])["precision"])


def test_no_leakage_from_test_rows():
    """Val/test satırlarını bozmak geliştirmede öğrenilen hiçbir değeri değiştirmez."""
    df = pd.DataFrame(rng.normal(size=(90, 4)), columns=list("abcd"))
    df["class_id"] = np.tile([0, 1], 45)
    dev = df[:60]
    before = M.NearestCentroid.fit(dev, list("abcd")).to_dict()
    df.loc[60:, list("abcd")] = 1e6
    assert before == M.NearestCentroid.fit(df[:60], list("abcd")).to_dict()


# ------------------------------------------------------------------ segmentasyon
def test_marker_and_iou_matching():
    ref = np.zeros((20, 40), int); pred = ref.copy()
    ref[2:8, 2:8] = 1; ref[2:8, 10:16] = 2; ref[12:18, 2:8] = 5
    pred[2:8, 2:16] = 1; pred[12:18, 30:36] = 2
    m = S.marker_match(pred, ref)
    assert (m["tp"], m["merged"], m["missed"], m["spurious"], m["split"]) == (1, 1, 1, 1, 0)
    assert S.iou_match(ref, ref) == [(1, 1, 1.0), (2, 2, 1.0), (5, 5, 1.0)]
    assert S.pixel_metrics(ref, ref)["dice"] == 1 and np.isnan(S.pixel_metrics(ref * 0, ref * 0)["dice"])
    assert S.count_summary(np.array([1, -1, 0, 2])) == pytest.approx(dict(mae=1, rmse=np.sqrt(1.5), bias=0.5, exact=0.25))


def test_objects_unique_and_split():
    r, c = np.ogrid[:120, :160]
    m = ((r - 60) ** 2 + (c - 50) ** 2 < 30 ** 2) | ((r - 60) ** 2 + (c - 100) ** 2 < 30 ** 2)
    m[2:5, 2:5] = True
    p = dict(open_radius=0, min_distance=15, smooth_sigma=2.0, min_area=100)
    lab = S.postprocess(m, p)
    assert sorted(np.unique(lab)) == [0, 1, 2]
    lab = S.postprocess(m, {**p, "min_distance": 0})
    assert lab.max() == 1
