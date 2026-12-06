# TerraSpectra: Hyperspectral Crop Disease Forecasting
### Data collection and preparation pipeline

This repository contains my part of the TerraSpectra project: turning raw hyperspectral satellite data into a clean,
documented and leakage-free dataset that the modeling team can train on.

**What the pipeline does**

1. Finds and loads hyperspectral data (NASA EMIT scenes, plus the Indian Pines benchmark for testing the code).
2. Inspects the data and runs exploratory analysis.
3. Cleans it: water-absorption bands, noisy bands, cloud/shadow masks, gaps.
4. Reprojects it (imagery with bilinear resampling, labels with nearest-neighbour so class values are never blended).
5. Smooths the spectra (Savitzky-Golay) and computes vegetation indices (NDVI, PRI, red-edge NDVI, NDRE, EVI, NDWI, SIPI).
6. Adds weather features from NASA POWER.
7. Cuts the image into patches and splits them into train / validation / test **by spatial blocks**.
8. Normalizes with **training-set statistics only**, handles class imbalance, and saves one HDF5 dataset.
9. Builds a Sentinel-2 NDVI time series with backward-looking weather features for forecasting, with a temporal split.
10. Validates everything with simple baseline models and generates the report, slides, demo and handover package.

> **Please read this first (honest status).**
> The pipeline was developed and tested on the *Indian Pines* benchmark. Its classes are crop types, **not diseases**, so
> any accuracy printed on that data only shows that the code works. Real disease forecasting needs a real scene plus
> field-verified disease labels (see "Using real data" below). The forecasting targets in this repository are
> **NDVI-change stress proxies**, not confirmed disease labels.

---

## Quick start

```bash
git clone <your-repo-url> && cd TerraSpectra_DataPrep
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If `rasterio` does not install with pip (common on Windows), use conda instead:

```bash
conda create -n terra python=3.11 -y && conda activate terra
conda install -c conda-forge gdal rasterio -y
pip install -r requirements.txt
```

Run the whole pipeline (no downloads, no logins):

```bash
python scripts/run_all.py --list        # see the steps
python scripts/run_all.py               # run the processing steps
python scripts/run_all.py --with-network   # also the steps that download data (steps 1 and 9)
```

Step 1 downloads the Indian Pines test data. If that download is blocked on your network, put
`Indian_pines_corrected.mat` and `Indian_pines_gt.mat` into `data/raw/indian_pines/` by hand.

Check the code with the unit tests (synthetic data, no downloads, takes a few seconds):

```bash
pytest tests -q
```

Open the demo (dataset explorer):

```bash
streamlit run scripts/demo_app.py
```

## The steps

| # | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `01_find_data_sources.py` | Searches EMIT scenes, prepares Indian Pines test data (needs internet) | `docs/source_log.csv`, `data/interim/indian_pines_*.npy` |
| 2 | `02_inspect_and_eda.py` | Metadata, band statistics, EDA figures | `data/metadata/scene_metadata.json`, `reports/figures/eda_*.png` |
| 3 | `03_clean_and_reproject.py` | Bad/noisy bands, masks, gap filling, quality report, reprojection | `data/interim/cleaned_reprojected.tif`, `quality_report.json` |
| 4 | `04_normalize_and_smooth.py` | Compares normalizations, picks Savitzky-Golay parameters | `data/interim/smoothed_reflectance.npy` |
| 5 | `05_features_weather_labels.py` | Vegetation indices, weather features, label alignment | `indices_cube.npy`, `labels_aligned.npy`, `weather_daily.csv` |
| 6 | `06_build_final_dataset.py` | Patches, spatial split, imbalance handling, final dataset | `data/processed/terraspectra_dataset.h5` |
| 7 | `07_documentation.py` | Data dictionary, preprocessing report, reproducibility check | `docs/data_dictionary.md`, `docs/reproducibility_check.md` |
| 8 | `08_baseline_validation.py` | Baseline models, random-vs-spatial split demonstration | `docs/baseline_results.md` |
| 9 | `09_ndvi_timeseries.py` | Sentinel-2 NDVI time series + weather -> forecasting table (needs internet) | `data/processed/forecasting_table.csv` |
| 10 | `10_forecast_baselines.py` | Forecasting baselines with purged temporal split and bootstrap CIs | `docs/forecast_baselines.md` |
| 11 | `11_report_and_slides.py` | Word report and PowerPoint built from the real results | `reports/*.docx`, `reports/*.pptx` |
| 12 | `12_handover_package.py` | Handover zip for the modeling team, file hashes | `outputs/TerraSpectra_Dataset_Handover.zip` |

Everything the scripts print and write comes from the data you run them on. Nothing in the reports is typed in by hand.

## Using real data

1. **Real scene.** `python scripts/real_data_1_download_emit.py` downloads one EMIT scene (needs a free NASA Earthdata login),
   orthorectifies a crop with the scene's own geolocation grid and applies the official cloud/cirrus mask. It also writes
   `data/labels/README_label_area.txt`, which tells you which lat/lon box your labels must fall in.
2. Run steps 2-4 again (they pick up the real scene automatically), then
   `python scripts/real_data_2_label_helpers.py`. It builds **field-visit candidate points** (CSV and KML for Google Earth)
   from NDVI/PRI stress screening. These are places to *check in the field*, **not labels**.
3. **Labels.** Save verified labels as `data/labels/field_points.csv` with the columns `lat,lon,label` (integer labels),
   or put a GeoJSON/Shapefile/GPKG with a `label` column into `data/labels/`. Run `real_data_2_label_helpers.py` again to
   validate them (inside the scene, on valid pixels, enough points per class), then
   `python scripts/run_all.py --start 5`.

Point labels are handled automatically: the patch size becomes 8x8 and a patch takes the class of the labelled pixels inside it.

## Design decisions (and why)

- **Spatial block split, non-overlapping patches.** Neighbouring pixels look alike, so a random pixel split lets the model
  "see" the test area during training and gives optimistic scores. Step 8 shows this difference on your data.
- **Train-only normalization.** Mean and standard deviation come from the training patches only; they are saved in
  `normalization_train_stats.npz` so the same transform can be applied to new data.
- **Labels are resampled with nearest-neighbour**, never bilinear.
- **Forecasting without look-ahead.** Weather features only look backwards, the split is by date, and training rows whose
  target looks into the validation/test period are purged. The best model is chosen on validation, not on test, and
  confidence intervals resample *dates* (cells in the same area are strongly correlated).
- **Fixed seeds (42)** everywhere; step 7 re-runs step 6 and compares content hashes.

## Folder structure

```
config/        config.yaml (bad-band ranges, target CRS/resolution, seed)
src/           reusable modules (cleaning, preprocessing, indices, patches, split, validation, forecast table, scene loader)
scripts/       numbered pipeline steps, run_all.py, demo_app.py, real-data helpers
tests/         unit tests (pytest)
handover/      loaders for the modeling team (PyTorch dataset example, forecasting loader)
docs/          data sources + files written by the scripts (data dictionary, dataset card, results)
reports/       figures, Word report, slides (generated)
data/          raw / interim / processed / labels / metadata (not tracked by Git, see below)
```

## Data and Git

Large and generated files (`data/`, `*.tif`, `*.h5`, `*.npy`, `outputs/*.zip`) are listed in `.gitignore`. Share the dataset
through a shared drive or the handover zip, not through GitHub. This is an internship project with confidential material:
keep the repository **private** unless your organisation allows otherwise.

## Known limitations

- Indian Pines is a benchmark with approximate wavelengths and no real coordinates; the georeference used for it is a
  placeholder that only exercises the reprojection code.
- Cloud/shadow masking uses a simple brightness heuristic on raw EMIT crops; the real-scene script uses the official mask.
- The weather "favourable day" rule (15-30 °C and humidity above 80 %) is a generic fungal-risk proxy, not disease-specific.
- Forecasting uses few dates over a small area; persistence ("no change") is a strong baseline for smooth NDVI series, and
  the scripts report honestly when a model does not beat it.
- A real disease-forecasting claim needs confirmed disease labels from the field.

## Author

Kailash Kumar, Data Associate L1 Intern, Infotact Solutions (Data Science & Machine Learning).
