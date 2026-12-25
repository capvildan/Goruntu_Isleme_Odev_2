"""Teslim dosyaları, protokol ve depo bütünlüğü."""
import json
import re
import subprocess

import nbformat
import numpy as np
import pandas as pd
import pytest
from nucseq import config, features as F, lock, model

ROOT = config.ROOT


def need(*paths):
    miss = [p for p in paths if not (ROOT / p).exists()]
    if miss:
        pytest.skip(f"henüz üretilmedi: {miss}")


def rd(p):
    need(p)
    return pd.read_csv(ROOT / p, dtype={"sequence": str})


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout.strip()


# ---------------------------------------------------------------- F1
def test_split():
    s = rd("split.csv")
    assert len(s) == 184 and s.split.value_counts().to_dict() == dict(dev=98, val=32, test=34, buffer=20)
    for r in s.itertuples():
        i = r.frame
        assert r.split == ("test" if i <= 16 else "val" if 22 <= i <= 37 else "dev" if i >= 43 else "buffer")
    t = s[s.split == "test"].groupby("sequence")["gt"].sum()
    assert t["01"] == 11 and t["02"] == 1
    assert config.SEED == 29001 + 2026


# ---------------------------------------------------------------- F2
def test_notebook_settings():
    need("UNet_Starter.ipynb")
    src = "\n".join(c.source for c in nbformat.read(ROOT / "UNet_Starter.ipynb", 4).cells if c.cell_type == "code")
    for s in ("SON_BES = '29001'", "[(1,16),(16,32),(32,64),(64,128)]", "self.bridge=block(128,256)", "lr=0.001", "P=256", "BS=8",
              "EPOCHS=12 if PILOT else 30", "binary_cross_entropy_with_logits", "epoch-best_epoch>=5", "z.sigmoid()>=0.5"):
        assert s in src, s


def test_training():
    t, c = rd("training.csv"), config.load().get("unet_training")
    assert c and t.epoch.tolist() == list(range(1, len(t) + 1)) and len(t) <= 30
    assert int(t.loc[t.val_dice.idxmax(), "epoch"]) == c["best_epoch"] and c["seed"] == 31027
    assert c["batch"] == 8 and c["patch"] == 256 and c["reference"] == "ST"


def test_unet_masks():
    need("best_model.pth")
    from PIL import Image
    files = sorted((config.COLAB / "binary").rglob("*.png"))
    assert len(files) == 164
    for p in files[::12]:
        x = np.array(Image.open(p))
        assert x.shape == (1024, 1024) and set(np.unique(x)) <= {0, 255}
    d = rd("results/segmentation/objects.csv")
    assert d.colab_agreement.dropna().min() > 0.999


# ---------------------------------------------------------------- F3–F5
def test_cells_and_frames():
    c, f = rd("cells.csv"), rd("frames.csv")
    assert len(F.FEATURES) == 24 and set(F.FEATURES + F.NORM_TEXTURE) <= set(c.columns)
    assert not c.duplicated(["method", "sequence", "frame", "object_id"]).any()
    assert set(c.split) == {"dev", "val", "test"} and ((c.valid == 1) == (c.touches_border == 0)).all()
    assert len(f) == 2 * 164 and len(F.frame_columns()) == 72
    q = c[(c.method == "B") & (c.sequence == "02") & (c.frame == 5) & (c.valid == 1)]
    r = f[(f.method == "B") & (f.sequence == "02") & (f.frame == 5)].iloc[0]
    assert r["shp_area__std"] == pytest.approx(q.shp_area.std(ddof=0)) and r.n_valid == len(q)


def test_selection_reproduces():
    c, s = rd("cells.csv"), rd("selection.csv")
    for m in "AB":
        t = model.rank_features(c[(c.method == m) & (c.split == "dev") & (c.valid == 1)], F.FEATURES)
        ref = s[(s.method == m) & (s.unit == "çekirdek")]
        assert model.top(t, 10) == model.top(ref, 10)
        np.testing.assert_allclose(t.fisher, ref.fisher, rtol=1e-6)


# ---------------------------------------------------------------- F6
def test_predictions_complete():
    p = rd("predictions.csv")
    g = p.groupby(["method", "experiment", "split"]).size()
    assert len(g) == 2 * 16 * 2
    for m in "AB":
        for e in ("D12", "D13", "D14", "D16"):
            assert g[m, e, "val"] == 32 and g[m, e, "test"] == 34
        ids = {e: set(p[(p.method == m) & (p.experiment == e)].sample_id) for e in ("D06", "D07", "D15")}
        assert ids["D06"] == ids["D07"] == ids["D15"]


def test_votes_reproduce():
    p = rd("predictions.csv")
    c, d = p[p.experiment == "D15"], p[p.experiment == "D16"]
    for r in d.itertuples():
        q = c[(c.method == r.method) & (c.sequence == r.sequence) & (c.frame == r.frame)]
        v = model.vote(q.pred_class.to_numpy(float), q.d0.to_numpy(), q.d1.to_numpy())
        assert (v["n0"], v["n1"]) == (r.n0, r.n1) and (v["pred"] == r.pred_class or v["pred"] is None)


def test_lock():
    need("results/lock/manifest.json", "metrics.csv")
    m = json.loads(lock.MANIFEST.read_text(encoding="utf-8"))
    for f, h in m["files"].items():
        assert lock.sha256(ROOT / f) == h, f
    one, two = lock.lock_commit(), git("log", "--reverse", "--format=%H", "--", "metrics.csv").splitlines()[0]
    assert one != two and subprocess.run(["git", "merge-base", "--is-ancestor", one, two], cwd=ROOT).returncode == 0
    assert "metrics.csv" not in git("ls-tree", "-r", "--name-only", one).splitlines()


def test_visual_guess_before_results():
    need("results/visual_guess/guesses.csv", "predictions.csv")
    a = git("log", "--reverse", "--format=%ct", "--", "results/visual_guess/guesses.csv").splitlines()
    b = git("log", "--reverse", "--format=%ct", "--", "predictions.csv").splitlines()
    if not a or not b:
        pytest.skip("commit edilmedi")
    assert int(a[0]) < int(b[0])


# ---------------------------------------------------------------- F8
def test_metrics_reproduce():
    p, m = rd("predictions.csv"), rd("metrics.csv")
    assert len(m) == 64
    for r in m.itertuples():
        q = p[(p.method == r.method) & (p.experiment == r.experiment) & (p.split == r.split)]
        x = model.class_metrics(q.true_class, q.pred_class)
        for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "coverage"):
            assert x[k] == pytest.approx(getattr(r, k), abs=1e-6, nan_ok=True)


def test_controls_present():
    for f in ("controls/visual_guess_summary", "controls/preprocessing", "controls/boundary_summary", "controls/error_objects",
              "bonus/b1_reference_masks", "bonus/b2_agreement", "bonus/b3_background", "bonus/b4_repeated_tracks"):
        assert len(rd(f"results/{f}.csv")) > 0


def test_partial_gt_has_no_frame_metric():
    s = rd("segmentation.csv")
    assert s[s.gt_status != "tam"].dice_gt.isna().all() and s[s.split == "test"].dice_gt.isna().all()


# ---------------------------------------------------------------- F9–F10
def test_report_values_defined():
    need("report/main.tex", "report/generated/values.tex")
    keys = set(re.findall(r"csname v@(.+?)\\endcsname", (ROOT / "report/generated/values.tex").read_text(encoding="utf-8")))
    used = set(re.findall(r"\\V\{([^}#]+)\}", "".join(p.read_text(encoding="utf-8") for p in (ROOT / "report").glob("*.tex"))))
    assert used and used <= keys, used - keys


def test_repo_clean():
    files = git("ls-files").splitlines()
    assert files
    bad = [f for f in files if f.lower().endswith((".tif", ".tiff", ".pth", ".zip", ".docx", ".rar")) or
           f.startswith(("data/", "masks/", "colab/", "figures/private/", "Teslimat/", "docs/yonerge/"))]
    assert not bad, bad
    assert all(f.startswith("figures/") for f in files if f.lower().endswith((".png", ".jpg", ".pdf")))
    for f in files:
        if f.endswith(".ipynb"):
            assert all(not c.get("outputs") for c in nbformat.read(ROOT / f, 4).cells), f


def test_no_attribution():
    log = git("log", "--format=%B").lower()
    assert not any(k in log for k in ("co-authored-by", "generated with", "anthropic", "noreply@"))  # dosya adı (CLAUDE.md) anmak atıf değildir


def test_deep_learning_only_in_unet():
    for p in [*(ROOT / "src").rglob("*.py"), *(ROOT / "scripts").glob("*.py")]:
        t = p.read_text(encoding="utf-8")
        if re.search(r"^\s*(import torch|from torch)", t, re.M):
            assert p.name in ("unet.py", "s00_check_env.py", "build_unet_notebook.py"), p


def test_deliverables():
    need("report/main.pdf")
    for f in ("README.md", "README.txt", "requirements.txt", "main.ipynb", "UNet_Starter.ipynb", "config.json", "split.csv", "training.csv", "segmentation.csv",
              "cells.csv", "frames.csv", "selection.csv", "predictions.csv", "metrics.csv", "best_model.pth", "figures"):
        assert (ROOT / f).exists(), f
