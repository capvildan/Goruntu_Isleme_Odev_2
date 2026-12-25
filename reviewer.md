# reviewer.md: İnceleme Kriterleri

Son incelemede her madde **kanıtla** işaretlenir. Kanıtı olmayan madde işaretlenmez.

## A. Deneysel bütünlük (önce bunlar)
- [ ] A1. Seed 31027 her adımda aynı; bloklar yönergedeki gibi; tampon kareler hiçbir hesaba girmiyor.
- [ ] A2. Normalizasyon, doldurma, ölçekleme, Fisher, merkezler yalnız geliştirmeden (sızıntı testi).
- [ ] A3. Son işlem ve D12 seçimi yalnız doğrulamadan.
- [ ] A4. Tahmin commit'i metrik commit'inden önce; sonrasında `predictions.csv` ve ayarlar değişmemiş.
- [ ] A5. Görsel tahminler insan tarafından, sayısal sonuçlardan önce kaydedilmiş.
- [ ] A6. Derin öğrenme yalnız B segmentasyonunda; önceden eğitilmiş ağırlık yok.
- [ ] A7. Model girdisinde dosya adı, sekans, zaman, konum, kimlik yok.

## B. Yönerge kapsamı
- [ ] B1. `docs/YONERGE_GEREKSINIMLER.md` içindeki her R-xx için çıktı var.
- [ ] B2. 32 deney × {val, test}; altı test karışıklık matrisi × {A, B} raporda.
- [ ] B3. Üç kontrol incelemesi ve hata galerisi.
- [ ] B4. Bonuslar ana deneylerden ayrı gösterilmiş.

## C. Bilimsel dil
- [ ] C1. ST ve GT sonuçları ayrı; her tabloda referans türü ve n.
- [ ] C2. Yeni kayıtlara genelleme, cihaz/hastalık/hücre tipi iddiası yok.
- [ ] C3. Çekirdekler bağımsız biyolojik örnek sayılmıyor; tekrarlanan izler ve vize örtüşmesi yazılı.
- [ ] C4. Beş tartışma sorusu kendi sayılarımızla yanıtlanmış; olumsuz bulgular gizlenmemiş.

## D. Rapor
- [ ] D1. IEEE conference düzeni; gövde 12–18 sayfa; ilk sayfada ad, no, GitHub.
- [ ] D2. Her şekil/tablo numaralı, metinde anılmış, yorumlanmış; taşma ve çakışma yok.
- [ ] D3. Rapordaki sayılar CSV'lerle aynı.

## E. Depo ve teslim
- [ ] E1. Yönerge s.12 dosya listesinin tamamı.
- [ ] E2. Git'te ham görüntü, maske, gömülü notebook çıktısı yok.
- [ ] E3. pytest yeşil; `main.ipynb` temiz oturumda çalışıyor.
- [ ] E4. Commit mesajları Türkçe, atıf satırı yok.
