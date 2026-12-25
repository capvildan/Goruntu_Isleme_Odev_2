"""F1: veri envanteri, zaman blokları, anotasyon kapsamı ve iz kesişimleri (R-01 … R-07).

Referans dosyaları burada yalnız varlık, kapsam ve kimlik sayımı için okunur; hiçbir kalite metriği üretilmez.

GT kapsamı: bir GT/SEG karesi, o karedeki her TRA işareti bir GT/SEG nesnesiyle örtüşüyorsa "tam",
aksi halde "kısmi" kabul edilir.
"""
from itertools import combinations

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from nucseq import config, io
from nucseq.runlog import RunLogger

OUT = config.RESULTS / "inventory"


def coverage(seg: np.ndarray, tra: np.ndarray) -> tuple[int, int, int]:
    ids = np.unique(tra[tra > 0])
    covered = np.unique(tra[(tra > 0) & (seg > 0)])
    return len(np.unique(seg[seg > 0])), len(ids), len(covered)


def main(run) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    vize = pd.read_csv(config.ROOT / "config" / "vize_selected_frames.csv", dtype={"sequence": str})
    vize_group = {(r.sequence, r.frame): r.group for r in vize.itertuples()}
    rows, cov, tracks = [], [], {}
    with io.inventory_access():
        for s in config.SEQUENCES:
            found = sorted(int(p.stem[1:]) for p in (config.data_root() / s).glob("t*.tif"))
            assert found == list(range(config.N_FRAMES))
            for i in found:
                x, g = io.read_image(s, i), config.group_of(i)
                gt, tra = io.read_label(s, i, "GT"), io.read_label(s, i, "TRA")
                has_st = io.label_path(s, i, "ST").exists()
                state = "yok"
                if gt is not None:
                    n_seg, n_tra, n_cov = coverage(gt, tra)
                    state = "tam" if n_cov == n_tra else "kısmi"
                    cov.append(dict(sequence=s, frame=i, split=g, n_gt=n_seg, n_tra=n_tra, n_tra_covered=n_cov,
                                    coverage=round(n_cov / n_tra, 4), status=state))
                tracks[s, i] = set(np.unique(tra[tra > 0]).tolist())
                rows.append(dict(sequence=s, frame=i, split=g, class_id=config.CLASS[s], height=x.shape[0],
                                 width=x.shape[1], dtype=str(x.dtype), min=int(x.min()), max=int(x.max()),
                                 mean=round(float(x.mean()), 4), gt=int(gt is not None), st=int(has_st), tra=1,
                                 gt_coverage=state, vize_group=vize_group.get((s, i), "")))
                run.trace(sequence=s, frame=i, split=g, mean=float(x.mean()), max=int(x.max()))
    split = pd.DataFrame(rows)
    split.to_csv(config.ROOT / "split.csv", index=False)
    cov = pd.DataFrame(cov)
    cov.to_csv(OUT / "gt_coverage.csv", index=False)
    run.info("Kare sayıları:\n" + split.groupby(["split", "sequence"]).agg(
        n=("frame", "size"), gt=("gt", "sum"), vize=("vize_group", lambda v: (v != "").sum())).to_string())
    run.info("GT kapsamı:\n" + cov.to_string())

    over = []
    for s in config.SEQUENCES:
        ids = {g: set().union(*(tracks[s, i] for i in range(config.N_FRAMES) if config.group_of(i) == g))
               for g in config.GROUPS}
        for a, b in combinations(("test", "val", "dev"), 2):
            k = len(ids[a] & ids[b])
            over.append(dict(sequence=s, block_a=a, block_b=b, n_a=len(ids[a]), n_b=len(ids[b]), shared=k,
                             shared_of_a=round(k / len(ids[a]), 4), shared_of_b=round(k / len(ids[b]), 4)))
    over = pd.DataFrame(over)
    over.to_csv(OUT / "track_overlap.csv", index=False)
    run.info("İz kesişimleri:\n" + over.to_string())
    # Referans sayılar: yalnız geliştirme ve doğrulama (test sayıları kilit sonrası s08'de)
    ref = [dict(sequence=s, frame=i, split=config.group_of(i), ref_count=len(v)) for (s, i), v in tracks.items()
           if config.group_of(i) in ("dev", "val")]
    pd.DataFrame(ref).to_csv(OUT / "reference_counts_devval.csv", index=False)

    dev = split[split.split == "dev"]
    lo, hi = int(dev["min"].min()), int(dev["max"].max())
    config.update("intensity_range", {"lo": lo, "hi": hi, "source": "iki sekansın 98 geliştirme karesi, ortak min–maks"})
    run.info(f"Ortak yoğunluk aralığı (geliştirme): [{lo}, {hi}]")
    run.event("split", dev=int((split.split == "dev").sum()), val=int((split.split == "val").sum()),
              test=int((split.split == "test").sum()), lo=lo, hi=hi)


if __name__ == "__main__":
    with RunLogger("s01_inventory") as run:
        main(run)
