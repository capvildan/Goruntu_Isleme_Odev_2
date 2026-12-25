# İlerleme Kaydı

En yeni kayıt altta. Faz işaretleri `docs/PLAN.md`, kabul kriterleri `docs/ACCEPTANCE_CRITERIA.md`.

## Kişiden beklenenler
| # | İş | Neden | Durum |
|---|---|---|---|
| 1 | On görsel tahmin (G01–G10: 01 mi, 02 mi?) | Yönerge s.9: sayısal sonuçlardan önce, insan tarafından | geldi (2026-12-25) |
| 2 | Colab: pilot, ardından `PILOT=False` eğitim; `UNet_final_31027.zip` → `colab/` | Yönerge s.17 | tamam (2026-12-25, kişinin oturumuyla tarayıcıdan çalıştırıldı) |
| 3 | GitHub deposu ve push onayı | Yönerge s.12, bağlantı raporun ilk sayfasında | tamam (2026-12-25, `main` gönderildi) |

## Kayıtlar
### 2026-12-25 · F0–F1
- Yönerge okundu, R-xx matrisine çevrildi; ortam, paketler, LaTeX ve veri seti doğrulandı (`logs/runs`, s00).
- `split.csv`: 98 geliştirme, 32 doğrulama, 34 test, 20 tampon.
- Testteki 12 GT/SEG karesinin tamamı kısmi. Bu yüzden testte tam kare GT metriği verilmez (R-24), nesne eşleştirmesi kullanılır.
- Test izlerinin çoğu geliştirmede de var (01: 22/23, 02: 21/32). Yeni kayda genelleme iddiası kurulmaz.

### 2026-12-25 · F2 hazırlık
- Kör tahmin formu üretildi. Colab defteri hazırlandı; eğitim kodu değiştirilmedi, yalnız donanım ve süre kaydı eklendi.
- Defter yerelde pilot modda uçtan uca çalıştı (12 epoch). Pilot ağırlıkları nihai sonuçta kullanılmaz.

### 2026-12-25 · F3 (A yöntemi)
- Seçim kuralı taramadan önce sabitlendi: nesne F1 → sayım MAE → ST Dice → liste sırası; yalnız 32 doğrulama karesi.
- 1. turun en iyisi ızgaranın kenarında çıktı. Tur durduruldu, tablosu `tuning_A_raw_round1.csv` olarak saklandı, ızgara bir kez genişletildi.

- Seçilen A ayarı: Gauss 15, blok 151, c 0,03, açma r3, tepe uzaklığı 35, en küçük alan 1200. Doğrulamada vize ayarı → yeni ayar: nesne F1 0,604 → 0,958; sayım MAE 3,91 → 0,88; ST Dice 0,812 → 0,943.
- Genişletilmiş ızgarada da c, Gauss ve alan kenarda. İlk sekiz ayar 0,01 F1 içinde; aynı 32 kareye aşırı uyum olmasın diye tarama durduruldu ve raporda yazıldı.
- Hat ayrı kopyada uçtan uca prova edildi (s05–s11 ve PDF). Bulunan hatalar: B1'de geliştirmede tek sınıf kalınca tanımsız merkez (artık NA), tabloda sabit öznitelik.

### 2026-12-25 · F2 görsel tahmin
- On tahmin proje sohbetinde sinan tarafından yazıldı (`1 2 1 2 2 2 1 1 2 1`) ve hiçbir tahmin ya da metrik üretilmeden önce kaydedildi. Cevap anahtarıyla karşılaştırma s08'de yapılır.
- Tahmini kimin yaptığı (Vildan mı, sinan mı) bilinmiyor; raporda "kişisel gözlem" diye geçer, yazmadan önce sorulacak.

### 2026-12-25 · F2–F9 gerçek koşu
- Colab (Tesla T4): pilot sorunsuz; nihai eğitim 10 epoch, 213.9 sn, seçilen epoch 5, doğrulama ST Dice 0.9549. Defter: kişinin Drive'ında `UNet_Starter.ipynb`.
- 1. commit `e40a54f` (ayarlar + tahminler), 2. commit `ef81066` (test ölçütleri). Aradan sonra tahmin ve ayar dosyaları değişmedi.
- Test: Dice A 0.942, B 0.960; sayım MAE A 0.59, B 1.00; çekirdek düzeyi en iyi DD 0.734 (A-D10); D12–D14 iki yöntemde 1.000; D15 A 0.568, B 0.542; D16 A 0.588, B 0.735.
- Görsel tahmin 6/10; D12 10/10.
- B3: yalnız kare ortalama yoğunluğu testte 1.000 verir; rapor bu kısayolu açıkça tartışır.
- Rapor 23 sayfa (gövde 18, ekler 19'dan başlar); 48 test geçti.

## Kararlar
| Karar | Gerekçe |
|---|---|
| Sınıra değen nesne sayılır, sınıflandırmaya girmez | Kesik nesnenin şekil ölçüleri geçersiz; kural iki yöntemde aynı |
| Doluluğu 0,80 altındaki nesne yalnız işaretlenir | Dışlamak birleşme hatalarını gizler |
| Kod provası ayrı kopyada, doğrulama karelerini test gibi kullanarak yapıldı | Gerçek test sonucu görülmeden hata ayıklamak |

## Yönerge ile istek arasındaki çelişkiler
- Şu ana kadar çelişki yok. Not: bütün log ve şekiller saklanır, ancak veri görüntüsü içeren şekiller depoya girmez (s.12).
