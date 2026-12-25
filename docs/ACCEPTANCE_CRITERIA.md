# Kabul Kriterleri

Her kriter ölçülebilir; "Kanıt" sütunu doğrulayan test veya dosyadır.

| ID | Kriter | Kanıt |
|---|---|---|
| **F0** | | |
| AC-0.1 | Tüm paketler `.venv` içinde içe aktarılıyor, sürümler `requirements.txt` ile sabit | `scripts/s00_check_env.py` |
| AC-0.2 | Tectonic örnek bir IEEEtran belgesini derliyor | s00 logu |
| AC-0.3 | İki sekansta 92'şer kare, ST ve TRA tam | s00 logu |
| **F1** | | |
| AC-1.1 | 184 satır; 34 test, 32 doğrulama, 98 geliştirme, 20 tampon | `test_split` |
| AC-1.2 | Testte GT/SEG 01: 11, 02: 1 | `test_split` |
| AC-1.3 | Blok çiftlerinin iz kesişimi sekans başına sayılmış | `results/inventory/track_overlap.csv` |
| AC-1.4 | Her GT/SEG karesi "tam" veya "kısmi" olarak sınıflanmış | `results/inventory/gt_coverage.csv` |
| **F2** | | |
| AC-2.1 | Görsel tahmin commit'i, sayısal sonuç commit'lerinden önce | git geçmişi |
| AC-2.2 | Defterde mimari ve hiperparametreler yönergeyle aynı, SON_BES=29001 | `test_notebook_settings` |
| AC-2.3 | `training.csv` epoch'ları ardışık, seçilen epoch en yüksek val Dice | `test_training` |
| AC-2.4 | 164 maske, 1024×1024, değerler {0,255}; ağırlıklarla yerelde yeniden üretiliyor | `test_unet_masks` |
| **F3** | | |
| AC-3.1 | Vize ayarı ve yeni ayar aynı 32 doğrulama karesinde tablolanmış | `results/segmentation/tuning_*.csv` |
| AC-3.2 | Kare içinde kimlikler benzersiz ve ardışık; kenar kuralı iki yöntemde aynı | `test_objects_unique_and_split`, `test_cells_and_frames` |
| **F4** | | |
| AC-4.1 | GLCM ölçüleri dikdörtgen maskede scikit-image ile 1e−9 içinde aynı | `test_glcm_vs_skimage` |
| AC-4.2 | Maske dışı piksel değişince hiçbir öznitelik değişmiyor | `test_mask_isolation` |
| AC-4.3 | Sabit nesnede korelasyon, çarpıklık, basıklık ve normalize doku NA | `test_constant_object` |
| **F5** | | |
| AC-5.1 | Fisher ve Cohen elle hesaplanan örnekle aynı; sızıntı testi geçiyor | `test_selection`, `test_no_leakage` |
| **F6** | | |
| AC-6.1 | Yönergenin 4 örnek oylama satırı birebir çıkıyor | `test_vote_examples` |
| AC-6.2 | 32 deneyin her biri val ve testte kayıtlı | `test_predictions_complete` |
| AC-6.3 | Tahmin commit'i metrik commit'inden önce; dosya özeti (SHA-256) aynı | `test_lock` |
| **F8** | | |
| AC-8.1 | `metrics.csv` `predictions.csv`'den birebir yeniden hesaplanıyor | `test_metrics_reproduce` |
| AC-8.2 | Üç kontrol ve dört bonus sonuç dosyası mevcut, n'ler yazılı | `test_controls_present` |
| **F9** | | |
| AC-9.1 | Gövde 12–18 sayfa; ilk sayfada ad, no, bağlantı; taşan kutu yok | PDF kontrolü |
| AC-9.2 | Rapordaki her sayı üretilmiş makrodan veya tablodan geliyor | `report/generated/` |
| **F10** | | |
| AC-10.1 | `git ls-files` içinde veri görüntüsü/maske yok, notebook çıktıları boş | `test_repo_clean` |
| AC-10.2 | `main.ipynb` temiz çekirdekte uçtan uca çalışıyor | nbconvert logu |
