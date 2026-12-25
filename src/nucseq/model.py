"""Öznitelik seçimi, en yakın merkez, tek eşik, oylama ve sınıflandırma ölçütleri (yönerge s.7–9, 18, 19).

Bütün ``fit`` fonksiyonları yalnız geliştirme satırlarını alır.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EPS = 1e-12


# ----------------------------------------------------------------- temizleme ve ayrışma
@dataclass
class Cleaner:
    """Sonsuz → eksik; tamamen eksik veya sabit sütun işaretlenir; kalan eksik geliştirme medyanıyla dolar."""
    cols: list[str]
    median: np.ndarray
    status: list[str]          # ok | sabit | tamamen eksik

    @classmethod
    def fit(cls, df: pd.DataFrame, cols: list[str]) -> "Cleaner":
        x = finite(df[cols].to_numpy(float))
        med, status = [], []
        for v in x.T:
            v = v[~np.isnan(v)]
            status.append("tamamen eksik" if v.size == 0 else "sabit" if v.min() == v.max() else "ok")
            med.append(np.median(v) if v.size else np.nan)
        return cls(list(cols), np.array(med), status)

    @property
    def usable(self) -> list[str]:
        return [c for c, s in zip(self.cols, self.status) if s == "ok"]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        x = finite(df[self.cols].to_numpy(float))
        x = np.where(np.isnan(x), self.median, x)
        return pd.DataFrame(x, columns=self.cols, index=df.index)[self.usable]


def finite(x: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(x), x, np.nan)


def fisher_cohen(v0: np.ndarray, v1: np.ndarray) -> tuple[float, float]:
    m0, m1, s0, s1 = v0.mean(), v1.mean(), v0.std(ddof=1), v1.std(ddof=1)
    n0, n1 = len(v0), len(v1)
    sp = np.sqrt(((n0 - 1) * s0 ** 2 + (n1 - 1) * s1 ** 2) / (n0 + n1 - 2))
    return float((m1 - m0) ** 2 / (s1 ** 2 + s0 ** 2 + EPS)), float((m1 - m0) / sp) if sp > 0 else float("nan")


def rank_features(dev: pd.DataFrame, cols: list[str], rho_max: float = 0.90) -> pd.DataFrame:
    """Fisher sırası + |Spearman| ≥ rho_max erteleme. ``order`` son seçim sırasıdır (1 = ilk)."""
    y = dev["class_id"].to_numpy()
    cl = Cleaner.fit(dev, cols)
    raw = pd.DataFrame(finite(dev[cols].to_numpy(float)), columns=cols)
    z = cl.transform(dev)
    rows = []
    for c, st in zip(cols, cl.status):
        r = dict(feature=c, status=st)
        for k in (0, 1):
            v = raw[c].to_numpy()[y == k]
            v = v[~np.isnan(v)]
            r.update({f"n{k}": len(v), f"mean{k}": v.mean() if len(v) else np.nan,
                      f"std{k}": v.std(ddof=1) if len(v) > 1 else np.nan, f"median{k}": np.median(v) if len(v) else np.nan})
        r["fisher"], r["cohen_d"] = fisher_cohen(z[c].to_numpy()[y == 0], z[c].to_numpy()[y == 1]) if st == "ok" else (np.nan, np.nan)
        rows.append(r)
    t = pd.DataFrame(rows)
    t["fisher_rank"] = t.fisher.rank(ascending=False, method="first")
    by_score = t[t.status == "ok"].sort_values("fisher_rank").feature.tolist()
    rho = np.abs(np.atleast_2d(spearmanr(z[by_score].to_numpy()).statistic)) if len(by_score) > 2 else np.eye(len(by_score))
    kept, deferred, why = [], [], {}
    for i, c in enumerate(by_score):
        clash = [(rho[i, by_score.index(k)], k) for k in kept if rho[i, by_score.index(k)] >= rho_max]
        if clash:
            deferred.append(c)
            why[c] = max(clash)
        else:
            kept.append(c)
    order = {c: i + 1 for i, c in enumerate(kept + deferred)}
    t["order"] = t.feature.map(order)
    t["deferred"] = t.feature.isin(deferred).astype(int)
    t["correlated_with"] = t.feature.map(lambda c: why[c][1] if c in why else "")
    t["max_abs_rho"] = t.feature.map(lambda c: round(float(why[c][0]), 4) if c in why else np.nan)
    for k in (10, 5, 3, 1):
        t[f"top{k}"] = (t.order <= k).astype(int)
    return t


def top(sel: pd.DataFrame, k: int) -> list[str]:
    return sel[sel.order <= k].sort_values("order").feature.tolist()


# ----------------------------------------------------------------- karar kuralları
@dataclass
class NearestCentroid:
    cleaner: Cleaner
    mean: np.ndarray
    std: np.ndarray
    centers: np.ndarray        # 2 × p, z uzayında

    @classmethod
    def fit(cls, dev: pd.DataFrame, cols: list[str]) -> "NearestCentroid":
        cl = Cleaner.fit(dev, cols)
        x = cl.transform(dev).to_numpy()
        mu, sd = x.mean(0), x.std(0, ddof=0)
        z = (x - mu) / sd
        y = dev["class_id"].to_numpy()
        return cls(cl, mu, sd, np.stack([z[y == k].mean(0) for k in (0, 1)]))

    @property
    def dim(self) -> int:
        return len(self.cleaner.usable)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        z = (self.cleaner.transform(df).to_numpy() - self.mean) / self.std
        d = np.linalg.norm(z[:, None, :] - self.centers[None], axis=2)
        return pd.DataFrame({"d0": d[:, 0], "d1": d[:, 1], "pred": (d[:, 1] < d[:, 0]).astype(int)}, index=df.index)

    def to_dict(self) -> dict:
        return dict(features=self.cleaner.usable, median=dict(zip(self.cleaner.cols, self.cleaner.median.tolist())),
                    mean=self.mean.tolist(), std=self.std.tolist(), centers=self.centers.tolist())


@dataclass
class Threshold:
    """D11: eşik iki sınıf ortalamasının ortası; yön ortalamalardan. Eşitlikte sınıf 0."""
    cleaner: Cleaner
    feature: str
    threshold: float
    high_class: int

    @classmethod
    def fit(cls, dev: pd.DataFrame, feature: str) -> "Threshold":
        cl = Cleaner.fit(dev, [feature])
        v, y = cl.transform(dev)[feature].to_numpy(), dev["class_id"].to_numpy()
        m0, m1 = v[y == 0].mean(), v[y == 1].mean()
        return cls(cl, feature, float((m0 + m1) / 2), int(m1 > m0))

    dim = 1

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        v = self.cleaner.transform(df)[self.feature].to_numpy()
        one = v > self.threshold if self.high_class == 1 else v < self.threshold
        return pd.DataFrame({"d0": np.nan, "d1": np.nan, "pred": one.astype(int)}, index=df.index)

    def to_dict(self) -> dict:
        return dict(feature=self.feature, threshold=self.threshold, high_class=self.high_class)


def vote(pred: np.ndarray, d0: np.ndarray, d1: np.ndarray) -> dict:
    """Çoğunluk → ortalama uzaklık → sınıf 0. Boş karede karar yok (``pred=None``)."""
    pred = np.asarray(pred)
    n0, n1 = int((pred == 0).sum()), int((pred == 1).sum())
    if n0 + n1 == 0:
        return dict(n0=0, n1=0, mean_d0=np.nan, mean_d1=np.nan, pred=None, reason="karar yok")
    a, b = float(np.mean(d0)), float(np.mean(d1))
    if n0 != n1:
        k, why = int(n1 > n0), "çoğunluk"
    elif a != b:
        k, why = int(b < a), "oy eşitliği: ortalama uzaklık"
    else:
        k, why = 0, "ikinci eşitlik: sınıf 0"
    return dict(n0=n0, n1=n1, mean_d0=a, mean_d1=b, pred=k, reason=why)


# ----------------------------------------------------------------- ölçütler
def class_metrics(true, pred) -> dict:
    """``pred`` içinde NaN/None "karar yok"tur: doğrulukta hata, kendi sınıfında kaçırılmış örnek."""
    t = np.asarray(true, int)
    p = pd.to_numeric(pd.Series(list(pred), dtype="object"), errors="coerce").to_numpy(float)
    c = {f"c{i}{j}": int(((t == i) & (p == j)).sum()) for i in (0, 1) for j in (0, 1)}
    c.update({f"c{i}_none": int(((t == i) & np.isnan(p)).sum()) for i in (0, 1)})
    n0, n1 = int((t == 0).sum()), int((t == 1).sum())
    div = lambda a, b: a / b if b else float("nan")  # noqa: E731
    r0, r1 = div(c["c00"], n0), div(c["c11"], n1)
    return dict(n0=n0, n1=n1, accuracy=div(c["c00"] + c["c11"], n0 + n1), balanced_accuracy=(r0 + r1) / 2,
                precision=div(c["c11"], c["c11"] + c["c01"]), recall=r1,
                f1=div(2 * c["c11"], 2 * c["c11"] + c["c01"] + (n1 - c["c11"])),
                coverage=div(int((~np.isnan(p)).sum()), n0 + n1), **c)
