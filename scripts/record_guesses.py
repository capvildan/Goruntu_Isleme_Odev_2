"""F2: insan görsel tahminlerini kaydeder (R-70). Kullanım: record_guesses.py 1 2 1 1 2 2 1 2 1 2

Tahminler kişiden gelir; bu betik yalnız kaydeder, tahmin üretmez ve doğruluk hesaplamaz.
"""
import sys
from datetime import datetime

import _bootstrap  # noqa: F401
import pandas as pd
from nucseq import config
from nucseq.runlog import RunLogger

if __name__ == "__main__":
    g = [x.lstrip("0") for x in sys.argv[1:]]
    assert len(g) == 10 and set(g) <= {"1", "2"}, "Tam on tahmin gerekli (1 veya 2)"
    out = config.RESULTS / "visual_guess" / "guesses.csv"
    assert not out.exists(), "Tahminler zaten kayıtlı; değiştirilmez."
    with RunLogger("record_guesses") as run:
        pd.DataFrame([dict(code=f"G{i + 1:02d}", guess=f"0{x}", recorded_at=datetime.now().isoformat(timespec="seconds"))
                      for i, x in enumerate(g)]).to_csv(out, index=False)
        run.info("On görsel tahmin kaydedildi (sayısal sonuçlardan önce).")
