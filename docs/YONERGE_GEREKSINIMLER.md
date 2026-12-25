# Yönerge Gereksinim Matrisi

Kaynak: `Goruntu_Isleme_Final_Odevi_2026-2027_v5.docx`. "s." yönerge sayfasıdır. Faz sütunu `docs/PLAN.md`'ye bağlanır.

## Veri ve bölünme
| ID | s. | Gereksinim | Faz |
|---|---|---|---|
| R-01 | 2 | Envanter: sayısal zaman sırası; boyut, veri tipi, yoğunluk aralığı, GT/ST/TRA varlığı | F1 |
| R-02 | 2 | Resmî yarışma test arşivi kullanılmaz | F1 |
| R-03 | 2 | Bloklar: test 0–16, doğrulama 22–37, geliştirme 43–91, tampon 17–21 ve 38–42 → 34/32/98 kare | F1 |
| R-04 | 2 | GT/SEG kapsamı doğrulanır (testte 01: 11, 02: 1 dosya); GT ve ST ayrı raporlanır; bloklar değişmez | F1, F8 |
| R-05 | 2 | Seed = son beş hane + 2026 = 31027; eğitim, karıştırma ve örnek seçiminde | F1 |
| R-06 | 2 | İki yöntemde aynı `split.csv`; yama ve çekirdek bölünmeden sonra | F1 |
| R-07 | 2 | TRA kimliklerinin bloklar arası kesişimi sekans içinde sayılır; vize kareleriyle örtüşme raporlanır | F1 |
| R-08 | 2 | Yeni sekanslara genelleme iddiası yok | F9 |

## Segmentasyon
| ID | s. | Gereksinim | Faz |
|---|---|---|---|
| R-10 | 3 | A: vize yöntemi ve parametreleri başlangıç noktası; işlem sırası gösterilir | F3 |
| R-11 | 3 | Değişiklik varsa eski/yeni ayar aynı doğrulama karelerinde karşılaştırılır; tüm parametreler yazılır; sekansa özel parametre yok | F3 |
| R-12 | 3 | B: verilen U-Net (4 seviye 16/32/64/128, darboğaz 256), 256×256 yama, adım 256, hedef ST>0 | F2 |
| R-13 | 3 | Tek model, iki sekansın geliştirme kareleri, rastgele başlangıç, Adam 0,001, batch 8 | F2 |
| R-14 | 3 | BCEWithLogits + Dice; ≤30 epoch; doğrulama Dice 5 epoch iyileşmezse dur | F2 |
| R-15 | 3 | En yüksek ortalama kare Dice (doğrulama ST) → `best_model.pth` | F2 |
| R-16 | 3 | Sigmoid bir kez, olasılık ≥ 0,50, özgün boyut geri kurulur | F2 |
| R-17 | 3 | Normalizasyon yalnız geliştirmeden; test maskesi eğitime girmez | F2 |
| R-18 | 3 | Kayıp ve Dice eğrileri, seçilen epoch, donanım, süre, batch değişikliği | F2 |
| R-19 | 3, 17 | Colab'da önce PILOT=True (12 epoch), sonra oturum yenilenip PILOT=False; 164 maske; ZIP indirilir | F2 |
| R-20 | 4 | Maske temizliği (gerekenler), öncesi/sonrası karşılaştırması, gerçek çekirdek kaybı incelemesi | F3 |
| R-21 | 4 | Bağlı bileşen + gerekirse uzaklık dönüşümü/watershed, birleşmiş tam karede | F3 |
| R-22 | 4 | Kare içinde benzersiz kimlik; kutu, maske, ham karşılık; kenar/bozuk nesne kuralı önceden ve iki yönteme aynı | F3 |
| R-23 | 4 | Dice, IoU, kesinlik, duyarlılık; kare başına, sekans ve toplam özeti | F8 |
| R-24 | 4 | Sayım: e = tahmin − referans (TRA benzersiz kimlik); MAE, RMSE, yanlılık, tam eşleşme | F8 |
| R-25 | 4 | Süre ms/kare: ön işleme + tahmin + son işlem; eğitim ayrı | F3 |
| R-26 | 4 | Yalnız kapsamı doğrulanmış bölgeler; belirlenemezse tam kare GT metriği yok; referans türü ve n; tanımsız = NA | F8 |
| R-27 | 4 | Her sekanstan ≥1 örnek: ham, referans, iki yöntemin son işlem öncesi/sonrası maskeleri aynı ölçekte | F8 |

## Öznitelikler
| ID | s. | Gereksinim | Faz |
|---|---|---|---|
| R-30 | 5 | 24 öznitelik (8 yoğunluk, 8 şekil, 8 doku); tanım + formül + anlam ek tablosu | F4, F9 |
| R-31 | 5 | Yöntem başına tablo, satır = bir karedeki çekirdek; kimlik alanları matris dışında | F4 |
| R-32 | 5 | Yoğunluk yalnız maske içi ham pikselden; sabit aralık/kutu; sıfır olasılık atlanır | F4 |
| R-33 | 5 | Dairesellik 4πA/P², doluluk A/dışbükey, eksen oranı uzun/kısa; çevre kestirimi ve sıfır bölme kuralı yazılır | F4 |
| R-34 | 5 | GLCM yalnız iki ucu çekirdek içinde olan çiftler; simetrik, toplam 1 | F4 |
| R-35 | 5 | GLCM deneyi: geliştirme alt kümesi, {16,32}×{1,2}, dört yön; kontrast, homojenlik, kullanılabilir nesne; ortak ayar önerisi | F4 |
| R-36 | 6 | Ana ayar L=32, d=1; q=min(L−1,⌊Lx⌋); geçerli yönlere eşit ağırlık; tanımsız korelasyon NA | F4 |
| R-37 | 6 | ddof=0 (piksel, kare özeti, z); ddof=1 (Fisher, Cohen) | F4, F5 |
| R-38 | 6 | Çarpıklık/basıklık bias=False, fisher=True; entropi 256 kutu, bit | F4 |
| R-39 | 6 | Histogram ve GLCM aralığı geliştirme ortak min–maks; dışı kırpılır; ayarlar `config.json`'da | F4 |
| R-40 | 6 | 8 komşuluk; `regionprops.perimeter`; axis_major/minor; sıfır payda NA | F4 |
| R-41 | 6 | D07 ön işleme: ham / kare min–maks / CLAHE (uint8, clip 2.0, 8×8, /255); aralık [0,1]; maskeler sabit | F7 |

## İstatistik ve seçim
| ID | s. | Gereksinim | Faz |
|---|---|---|---|
| R-50 | 7 | Sınıf başına geçerli n, ortalama, ss, medyan; ≥1 yoğunluk, şekil, doku aynı eksende | F5 |
| R-51 | 7 | Histogram + kutu, 2B saçılım, korelasyon ısı haritası, ilk 10 sıralama grafiği (A ve B) | F5 |
| R-52 | 7 | Sonsuz → eksik; tamamen eksik/sabit sütun işaretlenir; geliştirme medyanı (tek değer) | F5 |
| R-53 | 7 | Fisher (ε=1e−12), Cohen d (birleşik sapma) | F5 |
| R-54 | 7 | Fisher sırası + \|Spearman\| ≥ 0,90 erteleme; yetmezse geri ekle ve işaretle | F5 |
| R-55 | 7 | z-puanı; ilk 10/5/3/1 saklanır; fiilî boyut bildirilir; 72 kare sütunu için seçim yeniden | F5 |

## 32 ana deney
| ID | s. | Gereksinim | Faz |
|---|---|---|---|
| R-60 | 8 | D01–D10 en yakın merkez, Öklid, eşitlikte sınıf 0 | F6 |
| R-61 | 8 | D11 orta nokta eşiği, yön geliştirme ortalamalarından | F6 |
| R-62 | 8 | D12 doğrulamada kare çoğunluk BA ile D08–D10'dan seçim (eşitlikte az özellik); oy eşitliği → ort. uzaklık → sınıf 0 | F6 |
| R-63 | 8 | D13 72 özet, D14 seçilmiş 10; tek nesnede ss=0 | F6 |
| R-64 | 18 | D15 şekil 8 + çekirdek içi normalize doku 8; M=m → eksik, sayısı bildirilir; D06/D07/D15 aynı nesneler | F6 |
| R-65 | 18 | D06/D07/D15 BA ve F1 yan yana (val, test); D15−D06 yüzde puan; D07−D06 ayrı | F8, F9 |
| R-66 | 19 | D16: d₀, d₁, n₀, n₁, ort. uzaklık, gerekçe `predictions.csv`'de; boş kare "karar yok"; kare listesi split.csv'den | F6 |
| R-67 | 19 | D12–D16 karşılaştırması; bir kare oylarıyla açıklanır | F9 |
| R-68 | 9 | Val/test ayrı; doğruluk, BA, kesinlik, duyarlılık, F1; matris satır=gerçek; "karar yok" sütunu; kapsam oranı | F8 |
| R-69 | 9 | Yöntem başına sınıf başına çekirdek sayısı | F8 |

## Kontroller ve bonus
| ID | s. | Gereksinim | Faz |
|---|---|---|---|
| R-70 | 9 | Görsel tahmin: sayısal sonuçlardan ÖNCE, 5+5 doğrulama karesi, gizli ad, karışık sıra; D12 ile karşılaştırma | F2, F8 |
| R-71 | 9 | Ön işleme etkisi (R-41) | F7, F8 |
| R-72 | 9 | Sınır hatası: GT karelerinde IoU≥0,50 bire bir, en yüksekten; iki yöntemde de eşleşenlerde 6 ölçünün mutlak farkı | F8 |
| R-73 | 9 | Hata galerisi: birleşme, parçalanma, fazladan, kaçırma, yanlış sınıf; olası neden; eşleşmeyen sayılar | F8 |
| R-80 | 10 | B1 referans maskelerle D07 (3 p.) | F8 |
| R-81 | 10 | B2 ortak çekirdeklerde A-D07/B-D07 (2 p.) | F8 |
| R-82 | 10 | B3 arka plan ayırt ediciliği (3 p.) | F8 |
| R-83 | 10 | B4 tekrarlayan izler (2 p.) | F8 |

## Teslim
| ID | s. | Gereksinim | Faz |
|---|---|---|---|
| R-90 | 11 | Şablon tablolar 1–4 | F8, F9 |
| R-91 | 12 | Rapor bölümleri: Amaç ve veri, Yöntem, Bulgular, Tartışma; D06, D07, D12, D14, D15, D16 test matrisleri (A ve B) | F9 |
| R-92 | 12 | Teslim dosyaları (kök dizin listesi) | F10 |
| R-93 | 12 | Önce config + test tahminleri commit'i, sonra metrik commit'i; iki kimlik ve depo bağlantısı raporda | F6, F8 |
| R-94 | 12 | GitHub'da ham görüntü, maske, gömülü çıktı yok | tümü |
| R-95 | 13 | Beş tartışma sorusu sayısal kanıtla | F9 |
| R-96 | 13 | Kod temiz oturumda çalışır; rapor = CSV | F10 |
| R-97 | 14 | 12–18 sayfa (ekler hariç); ilk sayfada ad, öğrenci no, GitHub bağlantısı | F9 |
