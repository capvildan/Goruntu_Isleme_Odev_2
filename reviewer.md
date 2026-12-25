# reviewer.md: İnceleme Kriterleri

Son incelemede her madde **kanıtla** işaretlenir. Kanıtı olmayan madde işaretlenmez.

## A. Deneysel bütünlük (önce bunlar)
- [x] A1. Seed 31027 her adımda aynı; bloklar yönergedeki gibi; tampon kareler hiçbir hesaba girmiyor.
  - Kanıt: `test_split`, `test_notebook_settings`, `test_training` geçti; s04 Colab config'inde seed 31027, 98/32 kare doğrulandı.
- [x] A2. Normalizasyon, doldurma, ölçekleme, Fisher, merkezler yalnız geliştirmeden (sızıntı testi).
  - Kanıt: `test_no_leakage_from_test_rows`, `test_selection_reproduces` geçti.
- [x] A3. Son işlem ve D12 seçimi yalnız doğrulamadan.
  - Kanıt: `results/segmentation/tuning_*_post.csv` yalnız val satırları; `results/classification/d12_selection.csv` (D10, val DD 1.000).
- [x] A4. Tahmin commit'i metrik commit'inden önce; sonrasında `predictions.csv` ve ayarlar değişmemiş.
  - Kanıt: e40a54f (10:50:57) → ef81066 (10:53:28); `git diff e40a54f HEAD -- predictions.csv config.json cells.csv frames.csv selection.csv` boş; `test_lock` geçti.
- [x] A5. Görsel tahminler insan tarafından, sayısal sonuçlardan önce kaydedilmiş.
  - Kanıt: 48f0d6d (10:27:45) kilit commit'inden önce; tahminler proje sohbetinde kişi tarafından yazıldı; `test_visual_guess_before_results` geçti.
- [x] A6. Derin öğrenme yalnız B segmentasyonunda; önceden eğitilmiş ağırlık yok.
  - Kanıt: `test_deep_learning_only_in_unet` geçti; defterde ağırlık yükleme yok, model sıfırdan kuruldu (PILOT=False, 10 epoch).
- [x] A7. Model girdisinde dosya adı, sekans, zaman, konum, kimlik yok.
  - Kanıt: `test_cells_and_frames` model sütunlarını denetler; kimlik sütunları yalnız anahtar olarak tutulur.

## B. Yönerge kapsamı
- [x] B1. `docs/YONERGE_GEREKSINIMLER.md` içindeki her R-xx için çıktı var.
  - Kanıt: `test_deliverables`, `test_controls_present`, `test_predictions_complete` geçti (70 R maddesi bu testlere ve PLAN aşamalarına bağlı).
- [x] B2. 32 deney × {val, test}; altı test karışıklık matrisi × {A, B} raporda.
  - Kanıt: `metrics.csv` 64 satır (16 deney × 2 yöntem × 2 grup); Tablo VII ve Şekil 22 (D06, D07, D12, D14, D15, D16 × A, B).
- [x] B3. Üç kontrol incelemesi ve hata galerisi.
  - Kanıt: rapor IV-A, IV-B, IV-C ve IV-D; `results/controls/*.csv`.
- [x] B4. Bonuslar ana deneylerden ayrı gösterilmiş.
  - Kanıt: rapor V. bölüm "İsteğe Bağlı Deneyler", ayrı tablolar XII–XV ve Şekil 32.

## C. Bilimsel dil
- [x] C1. ST ve GT sonuçları ayrı; her tabloda referans türü ve n.
  - Kanıt: Tablo III başlığı ST/TRA ayrımını, Tablo IV GT çekirdek sayısını verir; testte GT kare Dice'ı NA (`test_partial_gt_has_no_frame_metric`).
- [x] C2. Yeni kayıtlara genelleme, cihaz/hastalık/hücre tipi iddiası yok.
  - Kanıt: IV-F Sınırlılıklar ve Sonuç; "başka kayıtlara genellenemez" açıkça yazılı.
- [x] C3. Çekirdekler bağımsız biyolojik örnek sayılmıyor; tekrarlanan izler ve vize örtüşmesi yazılı.
  - Kanıt: B4 ve IV-F; iz tekrar oranları (%95.7, %65.6) raporda.
- [x] C4. Beş tartışma sorusu kendi sayılarımızla yanıtlanmış; olumsuz bulgular gizlenmemiş.
  - Kanıt: IV-E beş soru; olumsuz bulgular (D15 şans düzeyi, D16 test düşüşü, B2 şans altı, B3 kısayolu) yazılı.

## D. Rapor
- [x] D1. IEEE conference düzeni; gövde 12–18 sayfa; ilk sayfada ad, no, GitHub.
  - Kanıt: IEEEtran conference; PDF 23 sayfa, ekler 19. sayfada başlar (gövde 18); ilk sayfada ad, numara, GitHub adresi. Not: depo henüz yok, adres kişi onayından sonra geçerli olacak.
- [x] D2. Her şekil/tablo numaralı, metinde anılmış, yorumlanmış; taşma ve çakışma yok.
  - Kanıt: PDF kontak tabakalarıyla gözden geçirildi, çakışma görülmedi. Not: son şekiller kaynakçadan sonraki sayfalara düşüyor (IEEE float yerleşimi).
- [x] D3. Rapordaki sayılar CSV'lerle aynı.
  - Kanıt: bütün sayılar `\V{...}` ile `report/generated/values.tex` üzerinden; `test_report_values_defined`, `test_metrics_reproduce` geçti.

## E. Depo ve teslim
- [x] E1. Yönerge s.12 dosya listesinin tamamı.
  - Kanıt: 16 dosya/klasörün tamamı kökte mevcut (`test_deliverables`).
- [x] E2. Git'te ham görüntü, maske, gömülü notebook çıktısı yok.
  - Kanıt: `git ls-files` içinde tif, pth, zip, data/, masks/, figures/private yok; iki defterde çıktı sayısı 0 (`test_repo_clean`).
- [x] E3. pytest yeşil; `main.ipynb` temiz oturumda çalışıyor.
  - Kanıt: pytest 48 geçti, 0 atlandı; `main.ipynb` sanal ortam çekirdeğiyle temiz oturumda baştan sona çalıştı: 36756 tahminden kayıtlı `predictions.csv` ile farklı olan 0, `metrics.csv` ile en büyük fark 4.9e-09.
- [x] E4. Commit mesajları Türkçe, atıf satırı yok.
  - Kanıt: `git log` içinde Co-Authored/Claude satırı 0 (`test_no_attribution`).
