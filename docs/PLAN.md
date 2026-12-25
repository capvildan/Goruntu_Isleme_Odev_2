# Fazlı Plan ve Kontrol Listesi

Her fazın kabul kriterleri `docs/ACCEPTANCE_CRITERIA.md` içindedir. İşaret: `[x]` bitti, `[~]` sürüyor/kişiyi bekliyor, `[ ]` başlamadı.

## F0 Kurulum ve proje yönetimi
- [x] Yönerge okundu, R-xx matrisine çevrildi
- [x] `.venv`, paketler, LaTeX, veri seti hazır ve doğrulandı
- [x] git deposu, kurallar, plan, kabul kriterleri, reviewer.md

## F1 Envanter ve bölünme (R-01…R-07)
- [x] `split.csv` (boyut, tip, aralık, GT/ST/TRA, kapsam, vize örtüşmesi)
- [x] TRA iz kesişimi tablosu
- [x] GT/SEG kapsam denetimi

## F2 Görsel tahmin ve U-Net (R-12…R-19, R-70)
- [x] Kör görsel tahmin formu üretildi (seed 31027)
- [x] On insan tahmini kaydedildi (**kişi**)
- [x] `UNet_Starter.ipynb` uyarlandı ve yerelde pilot denendi
- [x] Colab pilot + nihai eğitim (**kişi**), ZIP `colab/` altına kondu
- [x] `training.csv`, `best_model.pth`, maskeler içe aktarıldı ve doğrulandı

## F3 Son işlem ve nesneler (R-10, R-11, R-20…R-25)
- [x] A: vize ayarı ile yeni ayar aynı doğrulama karelerinde karşılaştırıldı
- [x] B: son işlem seçimi doğrulamada
- [x] 164 kare × 2 yöntem etiketli nesneler, süre ölçümü

## F4 Öznitelikler (R-30…R-40)
- [x] 24 öznitelik + normalize doku, birim testli
- [x] GLCM deneyi (16/32 × 1/2)
- [x] `cells.csv`, `frames.csv`

## F5 İstatistik ve seçim (R-50…R-55)
- [x] `selection.csv` (24 ve 72 sütun, A ve B)
- [x] Dağılım, saçılım, korelasyon, sıralama grafikleri

## F6 32 deney ve kilit (R-60…R-66, R-93)
- [x] D12 doğrulamada kesinleşti
- [x] `predictions.csv` + `config.json` → **1. commit (test metriği yok)**

## F7 Ön işleme kontrolü tahminleri (R-41)
- [x] Ham / min–maks / CLAHE D07 tahminleri

## F8 Test değerlendirmesi, kontroller, bonuslar (R-23…R-27, R-65…R-83)
- [x] `segmentation.csv`, `metrics.csv` → **2. commit**
- [x] Görsel tahmin, ön işleme, sınır hatası, hata galerisi
- [x] B1, B2, B3, B4

## F9 Rapor (R-90, R-91, R-95, R-97)
- [x] Şekiller, tablolar, IEEE LaTeX, PDF görsel kontrolü

## F10 Teslim ve son inceleme (R-92, R-94, R-96)
- [x] `main.ipynb` temiz oturumda çalıştı, README, requirements
- [x] pytest (birim, bütünlük, e2e) yeşil
- [x] `reviewer.md` maddeleri kanıtla işaretlendi
- [ ] GitHub deposu ve bağlantı (**kişi onayı**)
- [x] `Teslimat/` paketi
