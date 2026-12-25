"""F3: 164 karede iki yöntemin etiketli nesneleri ve aynı işlemcide ms/kare ölçümü (R-22, R-25).

Kenar kuralı (ölçümden önce sabit, iki yöntemde aynı): görüntü kenarına değen nesne sayıma girer, kesik şekli
ölçüleri bozduğu için öznitelik/sınıflandırma tablosunda ``valid=0`` olur. Doluluğu < 0,80 olan nesne
çıkarılmaz, ``distorted=1`` ile işaretlenir.

B için maskelerin asıl kaynağı Colab çıktısıdır. Aynı ağırlıklar burada yeniden çalıştırılarak hem süre
ölçülür hem de Colab maskeleriyle piksel uyumu denetlenir.
"""
import time

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from nucseq import config, io, segment
from nucseq.runlog import RunLogger
from PIL import Image

if __name__ == "__main__":
    with RunLogger("s05_objects") as run:
        from nucseq import unet
        cfg = config.load()
        config.update("object_rule", dict(border="sayılır, sınıflandırmada valid=0", distorted_solidity_below=0.80,
                                          connectivity=8))
        a, b, rg = cfg["method_A"], cfg["method_B"], cfg["intensity_range"]
        net = unet.load(config.ROOT / "best_model.pth")
        x0 = io.read_image("01", 43)
        unet.predict(net, x0, rg["lo"], rg["hi"]); segment.raw_mask_a(x0, a["raw"])   # ısınma
        rows = []
        for i, (s, f) in enumerate(io.frames()):
            img = np.array(io.read_image(s, f))
            for m in config.METHODS:
                t0 = time.perf_counter()
                raw = segment.raw_mask_a(img, a["raw"]) if m == "A" else unet.predict(net, img, rg["lo"], rg["hi"])
                t1 = time.perf_counter()
                lab = segment.postprocess(raw, (a if m == "A" else b)["post"])
                t2 = time.perf_counter()
                agree = np.nan
                if m == "B":
                    ref = np.array(Image.open(config.COLAB / "binary" / s / f"t{f:03d}.png")) > 0
                    agree = float((ref == raw).mean())
                    raw, lab = ref, segment.postprocess(ref, b["post"])
                io.write_objects(m, s, f, lab)
                rec = dict(method=m, split=config.group_of(f), sequence=s, frame=f, n_objects=int(lab.max()),
                           n_border=len(segment.touches_border(lab)), fg_raw=float(raw.mean()), fg_post=float((lab > 0).mean()),
                           ms_raw=1000 * (t1 - t0), ms_post=1000 * (t2 - t1), ms_total=1000 * (t2 - t0), colab_agreement=agree)
                rows.append(rec)
                run.trace(**rec)
            if (i + 1) % 20 == 0:
                run.info(f"{i + 1}/164 kare")
        d = pd.DataFrame(rows)
        out = config.RESULTS / "segmentation"
        out.mkdir(parents=True, exist_ok=True)
        d.to_csv(out / "objects.csv", index=False)
        run.info("Özet:\n" + d.groupby(["method", "split", "sequence"])[["n_objects", "n_border", "ms_raw", "ms_post", "ms_total"]].mean().round(2).to_string())
        run.info(f"Colab maskesi ile yerel yeniden üretim: en düşük piksel uyumu {d.colab_agreement.min():.6f}")
        assert d.colab_agreement.min() > 0.999
        run.event("objects", n_A=int(d[d.method == "A"].n_objects.sum()), n_B=int(d[d.method == "B"].n_objects.sum()),
                  min_agreement=float(d.colab_agreement.min()))
