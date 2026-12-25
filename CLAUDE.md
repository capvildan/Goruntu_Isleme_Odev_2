# CLAUDE.md: Final Projesi Kuralları

*Hücre çekirdeklerinden görüntü sekansını belirleme* (Görüntü İşleme, yüksek lisans final ödevi, 2026–2027 güz).

## 0. Doğruluk kaynağı
- **Tek doğruluk kaynağı ödev yönergesidir** (`Goruntu_Isleme_Final_Odevi_2026-2027_v5.docx`, v5, 19 sayfa).
- İzlenebilir hâli: `docs/YONERGE_GEREKSINIMLER.md` (`R-xx`). Her iş bir R-xx'e bağlanır.
- Başka bir talimat yönergeyle çelişirse yönerge kazanır, çelişki `progress.md`'ye yazılır.

## 1. Sabitler
- Öğrenci: Vildan ÇAP, no 264329001 → son beş hane `29001` → **seed = 31027**.
- Sınıflar: sekans 01 → 0, sekans 02 → 1 (pozitif sınıf 1).
- Bloklar (iki sekansta da): test 000–016, doğrulama 022–037, geliştirme 043–091; 017–021 ve 038–042 tampon.
- Tüm parametreler kökteki `config.json` içindedir; kodda gizli sabit bırakılmaz.

## 2. Değişmez deneysel kurallar (ihlal = deney geçersiz)
1. Derin öğrenme **yalnız** B yönteminin segmentasyonunda. Önceden eğitilmiş ağırlık ve ikinci model yok.
2. Bloklar değiştirilmez. Yama ve çekirdek çıkarımı bölünmeden sonra yapılır; tampon kareler hiçbir kümeye girmez.
3. Normalizasyon, medyan doldurma, z-puanı, Fisher/Cohen, seçim ve sınıf merkezleri **yalnız geliştirme** verisinden.
4. D12 kaynağı (D08/D09/D10) ve son işlem parametreleri **yalnız doğrulamada** seçilir.
5. **İki aşamalı test kaydı:** (i) ayarlar + `predictions.csv` commit'i, (ii) ayrı bir sonraki commit'te test metrikleri.
   Test GT/ST/TRA içeriği `nucseq.io` içinde kilitlidir; yalnız `lock.verify_and_grant()` sonrası açılır.
   İstisna: envanter adımı (`s01`) iz kimliği kesişimi ve anotasyon kapsamı için okur; kalite metriği üretmez.
6. Sekans etiketine göre farklı parametre seçilmez. Test maskesine elle düzeltme yapılmaz.
7. Dosya adı, sekans kodu, zaman, konum ve kimlik model girdisine giremez (`features.FEATURES` tek izinli liste).
8. GT ve ST sonuçları ayrı verilir; ST Dice "uzman maskesine göre başarı" diye sunulmaz. Eksik GT arka plan sayılmaz.
9. Tanımsız oran = `NA`. "Karar yok" karesi doğrulukta hata, kendi sınıfında kaçırılmış örnektir.
10. Görsel tahmin insan tarafından yapılır; Claude onun yerine tahmin üretmez.

## 3. Veri paylaşımı (s.12, s.14)
- Ham görüntü, maske ve bunları içeren şekil/notebook çıktısı git'e **girmez** (`figures/private/`, `masks/`, `colab/`).
- Git'e: kod, config, CSV/JSON, loglar, veri görüntüsü içermeyen grafikler.

## 4. Dizin yapısı
```
config.json split.csv training.csv segmentation.csv cells.csv frames.csv selection.csv predictions.csv metrics.csv
main.ipynb UNet_Starter.ipynb README.txt requirements.txt
src/nucseq/   kütüphane      scripts/  sıralı adımlar sNN_*.py     tests/   birim + bütünlük + e2e
results/      ara sonuçlar   logs/     runs/<zaman>_<adım>/ + runs_index.csv
figures/      charts, diagrams (repo), private (yerel)              report/  IEEE LaTeX
docs/         gereksinim, plan, kabul kriteri, log→görsel eşlemesi
```

## 5. Loglama
- Her script `RunLogger` kullanır: `run.log`, `events.jsonl`, `trace.jsonl`, `meta.json`; dizin `logs/runs_index.csv`. Loglar silinmez.
- Log → grafik/tablo eşlemesi `docs/LOG_GORSEL_ESLEME.md`.

## 6. Çalışma akışı
- Ortam `.venv` (Python 3.12): `.\.venv\Scripts\python scripts\sNN_*.py`; test `-m pytest -q`; rapor `tools\tectonic\tectonic.exe report\main.tex`.
- Her iş parçası: `progress.md` → `docs/PLAN.md` işareti → **Türkçe, ayrıntılı yerel commit**.
- Commit mesajında Co-Authored-By / Claude atfı **yok**. Push yalnız kişinin açık onayıyla.
