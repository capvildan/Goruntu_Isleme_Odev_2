"""F2: kör görsel tahmin formu (R-70).

Doğrulamadan sekans başına beş kare seed 31027 ile seçilir, adları gizlenip karıştırılır (G01…G10).
Geliştirmeden birer etiketli örnek eklenir. Bütün kareler aynı sabit gri aralıkta gösterilir; böylece
sekanslar arası parlaklık farkı korunur. Cevap anahtarı tahminler gelene kadar kişiye gösterilmez.
"""
import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from nucseq import config, io, viz
from nucseq.runlog import RunLogger

OUT = config.RESULTS / "visual_guess"

if __name__ == "__main__":
    with RunLogger("s02_visual_form") as run:
        OUT.mkdir(parents=True, exist_ok=True)
        if (OUT / "key.csv").exists():
            raise SystemExit("Form zaten üretildi; anahtar değiştirilmez.")
        rng = np.random.default_rng(config.SEED)
        n = config.CFG["visual_guess"]["n_per_sequence"]
        lo, hi = config.CFG["visual_guess"]["display_window"]
        val = {s: [f for q, f in io.frames("val") if q == s] for s in config.SEQUENCES}
        dev = {s: [f for q, f in io.frames("dev") if q == s] for s in config.SEQUENCES}
        examples = [(s, int(rng.choice(dev[s]))) for s in config.SEQUENCES]
        pick = [(s, int(f)) for s in config.SEQUENCES for f in rng.choice(val[s], n, replace=False)]
        pick = [pick[i] for i in rng.permutation(len(pick))]
        key = pd.DataFrame([dict(code=f"G{i + 1:02d}", sequence=s, frame=f) for i, (s, f) in enumerate(pick)])
        key.to_csv(OUT / "key.csv", index=False)
        pd.DataFrame(examples, columns=["sequence", "frame"]).to_csv(OUT / "examples.csv", index=False)

        viz.style()
        plt = viz.plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 5.8))
        for a, (s, f) in zip(ax, examples):
            viz.image(a, io.read_image(s, f), f"ÖRNEK: Sekans {s}", lo, hi)
        viz.save(fig, config.PRIVATE, "gorsel_tahmin_ornekler")
        fig, axes = plt.subplots(2, 5, figsize=(20, 8.4))
        for a, (_, r) in zip(axes.flat, key.iterrows()):
            viz.image(a, io.read_image(r.sequence, r.frame), "", lo, hi)
            a.set_title(r.code, fontsize=16)
        fig.tight_layout()
        viz.save(fig, config.PRIVATE, "gorsel_tahmin_formu")
        run.info(f"Form üretildi: {len(key)} kare, gösterim aralığı [{lo}, {hi}]. Anahtar: results/visual_guess/key.csv")
        run.event("visual_form", n=len(key), window=[lo, hi])
