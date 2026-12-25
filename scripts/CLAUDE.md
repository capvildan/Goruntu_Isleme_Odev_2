# scripts/ kuralları
- Sıra: s00 → s01 → s02 → (insan tahmini, Colab) → s03 A → s04 → s03 B → s05 → s06 → s07 → **1. commit** → s08 → **2. commit** → s09 → s10 → s11.
- Her betik `RunLogger` ile çalışır; ara ölçümler `run.trace`, kararlar `run.event`.
- s08 öncesinde hiçbir betik test kalite ölçütü üretmez. s07 çıktıları commit edildikten sonra değiştirilmez.
- Veri görüntüsü içeren şekil yalnız `config.PRIVATE` altına yazılır.
