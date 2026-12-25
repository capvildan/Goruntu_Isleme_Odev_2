# Hücre Çekirdeklerinden Görüntü Sekansını Belirleme

Görüntü İşleme yüksek lisans final projesi, 2026–2027 güz. **Vildan ÇAP, 264329001.** Seed: `29001 + 2026 = 31027`.

Fluo-N2DH-GOWT1 veri setinin 01 ve 02 sekanslarında iki segmentasyon yöntemi karşılaştırılır (A: ara sınavdaki klasik hat, B: sıfırdan eğitilen U-Net). Her iki yöntemin maskelerinden 24 öznitelik çıkarılır, basit karar kurallarıyla çekirdek ve kare düzeyinde sekans tahmin edilir (A/B × D01–D16 = 32 deney). Birincil sonuç D15 çekirdek düzeyi dengeli doğruluğudur.

> Depoda ham görüntü, maske, model ağırlığı veya görüntü içeren defter çıktısı **yoktur**. Bunlar özel teslim paketindedir.

## Kurulum
Python 3.12 (Windows 10, Intel i5-6300U, 8 GB RAM, GPU yok). U-Net eğitimi Google Colab GPU üzerindedir; donanım ve süre `config.json` → `unet_training` içindedir.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Veri: [Fluo-N2DH-GOWT1.zip](https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip) ([tanıtım sayfası](https://celltrackingchallenge.net/2d-datasets/)). `data/Fluo-N2DH-GOWT1/` altına açın veya `CELL_DATA_ROOT` ortam değişkeniyle yolunu verin.

`best_model.pth` ve `UNet_final_31027.zip` özel teslimdedir. İlki kök klasöre, ikincisi `colab/` altına konur.

## Çalıştırma sırası
| Sıra | Komut | Çıktı |
|---|---|---|
| 0 | `scripts/s00_check_env.py` | ortam denetimi |
| 1 | `scripts/s01_inventory.py` | `split.csv`, iz kesişimi, GT kapsamı |
| 2 | `scripts/s02_visual_form.py`, `scripts/record_guesses.py <10 değer>` | kör form, insan tahminleri |
| 3 | `UNet_Starter.ipynb` (Colab; önce `PILOT=True`, sonra `PILOT=False`) | `UNet_final_31027.zip` |
| 4 | `scripts/s03_tune_postprocess.py A` | A ayarı (doğrulama) |
| 5 | `scripts/s04_import_unet.py` | `training.csv`, `best_model.pth` |
| 6 | `scripts/s03_tune_postprocess.py B` | B son işlem ayarı (doğrulama) |
| 7 | `scripts/s05_objects.py` | etiketli nesneler, süre |
| 8 | `scripts/s06_features.py` | `cells.csv`, `frames.csv`, `selection.csv`, GLCM deneyi |
| 9 | `scripts/s07_predict_and_lock.py` | `predictions.csv`, kilit → **1. commit** |
| 10 | `scripts/s08_evaluate.py` | `segmentation.csv`, `metrics.csv`, kontroller, bonuslar → **2. commit** |
| 11 | `scripts/s09_charts.py`, `s10_image_figures.py`, `s11_tables.py` | şekiller, tablolar |
| 12 | `tectonic report/main.tex` | rapor |

`s08`, tahmin dosyaları birinci commit'tekiyle birebir aynı değilse çalışmaz. `main.ipynb` maskeden karara kadar her aşamayı yeniden hesaplar ve kayıtlı sonuçlarla karşılaştırır.

Defteri temiz bir oturumda çalıştırmak için (çekirdek sanal ortama bağlanır):

```
$env:JUPYTER_PATH = "$PWD\.venv\share\jupyter"
.\.venv\Scripts\python -m ipykernel install --sys-prefix --name gi-final
.\.venv\Scripts\python -m jupyter nbconvert --to notebook --execute main.ipynb --output main.executed.ipynb --ExecutePreprocessor.kernel_name=gi-final
```
Testler: `.\.venv\Scripts\python -m pytest -q`

## Dosyalar
| Dosya | İçerik |
|---|---|
| `config.json` | bütün parametreler |
| `split.csv` | sekans, kare, grup, tampon, boyut, yoğunluk, anotasyon |
| `training.csv` | epoch bazlı kayıp ve Dice |
| `segmentation.csv` | kare bazlı Dice/IoU (ST), sayım (TRA), GT nesne eşleşmesi, süre |
| `cells.csv`, `frames.csv` | çekirdek öznitelikleri, 72 kare özeti |
| `selection.csv` | n, ortalama, ss, medyan, Fisher, Cohen d, sıra, erteleme |
| `predictions.csv` | bütün tahminler; D15 için d₀, d₁; D16 için oylar ve gerekçe |
| `metrics.csv` | 32 deneyin doğrulama ve test ölçütleri |
| `results/` | tarama, kontrol ve bonus tabloları |
| `figures/charts`, `figures/diagrams` | veri görüntüsü içermeyen şekiller (`dashboard.html` etkileşimli) |
| `logs/` | koşu günlükleri; şekil eşlemesi `docs/LOG_GORSEL_ESLEME.md` |
| `docs/`, `progress.md`, `reviewer.md` | gereksinim matrisi, plan, kabul kriterleri, inceleme |

## Sınırlar
01 ve 02 yalnızca iki kayıttır ve test çekirdeklerinin çoğu geliştirme bloğunda da görünür. Sonuçlar yeni kayıtlara, cihaza, hastalığa veya hücre tipine genellenemez.
