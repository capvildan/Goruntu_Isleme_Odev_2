# tests/ kuralları
- `test_units.py`: veri gerektirmez. `test_integrity.py`: teslim dosyaları, kilit, depo temizliği. `test_e2e.py`: ham kareden tahmine yeniden üretim.
- Çıktı henüz yoksa ilgili test atlanır (skip); son incelemede hiçbir test atlanmamalıdır.
- Test geçsin diye tolerans genişletilmez; sapmanın nedeni bulunur.
