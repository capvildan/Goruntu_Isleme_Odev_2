# src/ kuralları
- `fit` adı taşıyan her fonksiyon yalnız geliştirme satırlarını alır; doğrulama/test satırı geçirilmez.
- Referans etiketleri yalnız `io.read_label` ile okunur (test kilidi orada).
- A ve B aynı öznitelik ve son işlem fonksiyonlarını kullanır; yönteme özel dal açılmaz.
- `torch` yalnız `unet.py` içinde içe aktarılır.
- `ops.py` ve `pipeline.py` vize projesinden aynen alınmıştır; değiştirilmez.
