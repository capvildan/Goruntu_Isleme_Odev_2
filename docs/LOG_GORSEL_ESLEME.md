# Log / Sonuç → Grafik ve Tablo Eşlemesi

Şekiller `scripts/s09_charts.py` (repo) ve `scripts/s10_image_figures.py` (özel), tablolar `scripts/s11_tables.py` ile üretilir.
Her koşu: `logs/runs/<zaman>_<adım>/{run.log, events.jsonl, trace.jsonl, meta.json}`; dizin `logs/runs_index.csv`.

| Kaynak | Üreten | Şekil (`figures/`) | Tablo (`report/generated/`) |
|---|---|---|---|
| `split.csv` (+ s01 trace: kare ortalaması, maksimum) | s01 | charts/split_timeline, charts/frame_intensity | tab_data |
| `results/inventory/track_overlap.csv`, `gt_coverage.csv` | s01 | charts/track_overlap | metin içi sayılar |
| `training.csv` (s04 trace: epoch kayıtları) | Colab, s04 | charts/training_curves | metin içi sayılar |
| `results/segmentation/tuning_A_raw.csv`, `tuning_*_post.csv` | s03 | charts/tuning | tab_tuning |
| `results/segmentation/objects.csv` (s05 trace: süre, ön plan) | s05 | charts/timing, charts/trace_timing | tab_segmentation (ms) |
| `segmentation.csv` (s08 trace) | s08 | charts/counts_timeline, dice_frames, error_types; private/masks_compare, overlays, cleaning | tab_segmentation, tab_segmentation_val, tab_gt_objects |
| `cells.csv` | s06 | charts/distributions, scatter_pair, correlation; private/normalization_example | tab_data (nesne sayıları) |
| `results/features/glcm_experiment.csv` (s06 trace) | s06 | charts/glcm_settings | tab_glcm |
| `selection.csv` | s06 | charts/ranking, fisher_bars | tab_separation, tab_selected |
| `predictions.csv` (s07 trace: merkezler, eşik) | s07 | charts/votes; private/vote_example | metin içi |
| `results/classification/d12_selection.csv` | s07 | – | tab_d12 |
| `metrics.csv` (s08 trace) | s08 | charts/experiments, confusions, d15_comparison, dimension | tab_experiments, tab_d15 |
| `results/controls/visual_guess_*.csv` | s08 | charts/visual_guess | metin içi |
| `results/controls/preprocessing.csv` | s08 | charts/preprocessing; private/preprocessing_example | tab_preprocessing |
| `results/controls/boundary_*.csv` | s08 | charts/boundary | tab_boundary |
| `results/controls/error_objects.csv` | s08 | private/error_gallery | metin içi |
| `results/bonus/b1…b4` | s08 | charts/bonuses | tab_b1 … tab_b4 |
| `logs/runs_index.csv`, bütün loglar | tümü | charts/log_runs, charts/dashboard.html (etkileşimli) | – |
| `config.json` | tümü | diagrams/flow, unet, protocol | tab_tuning |
