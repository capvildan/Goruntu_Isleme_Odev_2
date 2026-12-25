# Fazlı Plan ve Kontrol Listesi

Her fazın kabul kriterleri `docs/ACCEPTANCE_CRITERIA.md` içindedir. İşaret: `[x]` bitti, `[~]` sürüyor/kişiyi bekliyor, `[ ]` başlamadı.

## F0 Kurulum ve proje yönetimi
- [ ] Yönerge okundu, R-xx matrisine çevrildi
- [ ] `.venv`, paketler, LaTeX, veri seti hazır ve doğrulandı
- [ ] git deposu, kurallar, plan, kabul kriterleri, reviewer.md

## F1 Envanter ve bölünme (R-01…R-07)
- [ ] `split.csv` (boyut, tip, aralık, GT/ST/TRA, kapsam, vize örtüşmesi)
- [ ] TRA iz kesişimi tablosu
- [ ] GT/SEG kapsam denetimi

## F2 Görsel tahmin ve U-Net (R-12…R-19, R-70)
- [ ] Kör görsel tahmin formu üretildi (seed 31027)
- [ ] On insan tahmini kaydedildi (**kişi**)
- [ ] `UNet_Starter.ipynb` uyarlandı ve yerelde pilot denendi
- [ ] Colab pilot + nihai eğitim (**kişi**), ZIP `colab/` altına kondu
- [ ] `training.csv`, `best_model.pth`, maskeler içe aktarıldı ve doğrulandı

## F3 Son işlem ve nesneler (R-10, R-11, R-20…R-25)
- [ ] A: vize ayarı ile yeni ayar aynı doğrulama karelerinde karşılaştırıldı
- [ ] B: son işlem seçimi doğrulamada
- [ ] 164 kare × 2 yöntem etiketli nesneler, süre ölçümü

## F4 Öznitelikler (R-30…R-40)
- [ ] 24 öznitelik + normalize doku, birim testli
- [ ] GLCM deneyi (16/32 × 1/2)
- [ ] `cells.csv`, `frames.csv`

## F5 İstatistik ve seçim (R-50…R-55)
- [ ] `selection.csv` (24 ve 72 sütun, A ve B)
- [ ] Dağılım, saçılım, korelasyon, sıralama grafikleri

## F6 32 deney ve kilit (R-60…R-66, R-93)
- [ ] D12 doğrulamada kesinleşti
- [ ] `predictions.csv` + `config.json` → **1. commit (test metriği yok)**

## F7 Ön işleme kontrolü tahminleri (R-41)
- [ ] Ham / min–maks / CLAHE D07 tahminleri

## F8 Test değerlendirmesi, kontroller, bonuslar (R-23…R-27, R-65…R-83)
- [ ] `segmentation.csv`, `metrics.csv` → **2. commit**
- [ ] Görsel tahmin, ön işleme, sınır hatası, hata galerisi
- [ ] B1, B2, B3, B4

## F9 Rapor (R-90, R-91, R-95, R-97)
- [ ] Şekiller, tablolar, IEEE LaTeX, PDF görsel kontrolü

## F10 Teslim ve son inceleme (R-92, R-94, R-96)
- [ ] `main.ipynb` temiz oturumda çalıştı, README, requirements
- [ ] pytest (birim, bütünlük, e2e) yeşil
- [ ] `reviewer.md` maddeleri kanıtla işaretlendi
- [ ] GitHub deposu ve bağlantı (**kişi onayı**)
- [ ] `Teslimat/` paketi
