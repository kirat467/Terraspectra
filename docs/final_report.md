# TerraSpectra: Final project report (Nov 10 to Dec 10, 2026)

**Project:** Hyperspectral crop disease forecasting | **Team:** Kirat (models), Kailash (data), Sharath (frontend, API, integration)
**Important:** every result below comes from a **simulated** farm. No real disease data was used.

## 1. Problem and approach
Crop disease usually shows to the eye only after yield is lost. Hyperspectral cameras record 200 bands (400 to 2400 nm), and stress changes bands we cannot see. TerraSpectra turns weekly scans of a farm into a disease risk map, a 21-day forecast and priority zones (risk of 0.6 or more over at least 5 acres) that a farmer can visit.

## 2. Data
A simulated farm of 135 x 135 pixels (15 m, 1,013 acres, Mandya, Karnataka) with ten fields and six weekly scans (6 Oct to 10 Nov 2026), made by a physical leaf-reflectance model. Labels: healthy, early stress, visible stress, and masked water. Patches are 9 x 9 x 20 after PCA (20 components, fit on training blocks only): 6,180 patches split by spatial block (train 3,984, validation 1,080, test 1,116) so no pixel is shared between splits. A real NASA EMIT scene (285 bands, 60 m) was handled too, but it has no labels, so the dashboard shows only a relative vegetation-stress index for it, never a disease prediction.

## 3. Models
3D-CNN (3.7 thousand parameters), spectral Vision Transformer (1.2 million; 20 band tokens of 81 values), hybrid CNN + ViT (22 thousand), and logistic-regression baselines. Risk is 1 minus the probability of healthy. The forecast is a 21-day damped-trend rule, not a trained model.

## 4. Results (test blocks: 1,016 healthy, 71 early, 29 visible patches)
| Model | Macro F1 | Early recall | Visible recall |
|---|---|---|---|
| NDVI only | 0.48 | 0.15 | 0.21 |
| 3 band indices | 0.73 | 0.78 | 0.38 |
| PCA spectrum + logistic regression | **0.87** | 0.90 | **0.76** |
| 3D-CNN (3 seeds) | 0.65 +/- 0.04 | 0.85 | 0.12 |
| ViT | 0.54 +/- 0.01 | 0.65 | 0.05 |
| Hybrid | 0.59 +/- 0.03 | 0.80 | 0.03 |

The saved 3D-CNN run reached 97.2% accuracy, healthy recall 0.999, early-stress recall 0.873 and visible-stress recall 0.276. NDVI alone is clearly the weakest. A plain logistic regression beats every network, because the data is small (37 visible-stress training patches) and nearly linear in PCA space.

**Lead time.** On three new simulated farms with a 1% per-scan false-alarm budget, the median warning is 14 days for every detector. This equals the head start built into the simulator, so it does not predict real fields. What differs is reliability: NDVI flags only 74 to 76% of cases 14 days or more ahead, the CNN, red edge and water index 91 to 100%.

## 5. System
- **Dashboard** (Vite, React, deck.gl): risk map, six-scan timeline, priority zones, spectral signals, plain-English sentences, guided demo tour. URL switches: `?risk=cnn`, `?data=real`, `?api=URL`.
- **API** (FastAPI): health, dates, farm, fields, risk-index, risk-map and `POST /api/predict-tile`. Large tiles are processed in pieces; with halo at least 8 + (stride - 1) the stitched map is exactly equal to the whole-scene map, with 45 to 60% less memory (1024 x 1024 scene: 2,515 MB down to 1,107 MB).
- **Pipeline:** `python data/run_pipeline.py` goes from scene to patches, training, maps and checks in about 84 s and reproduces the committed results.
- **Quality:** about 269 automated tests (data, ML, API, frontend) and an 8-check integration test, all passing.

## 6. Limitations
1. Everything is simulated; real labelled scans are required before any claim about real farms.
2. Visible-stress recall is low and unstable (29 test patches; one patch is 3.4 points).
3. The CNN is over-confident (a field with only early stress looks as red as the worst field).
4. The forecast is a trend rule.
5. A flaw in `make_scene.py` labels a few dozen pond pixels as crop; it is documented, not yet fixed, and the models were not retrained after it.
6. The Docker image has never been built (no Docker daemon was available); only the file syntax was checked.

## 7. Future work
Real labelled scans; fix the pond labels and retrain; weighted loss and a longer simulated season; a severity output; a learned forecaster; build and test the Docker image.

## 8. Team contributions
Kirat: 3D-CNN, ViT, training and evaluation tools. Kailash: data collection and preprocessing, EMIT scene scripts. Sharath: simulator and patches, dashboard, risk-map code, ablation, tiling, API, pipeline, Docker files, integration checks and documentation. Files committed on a teammate's behalf are marked as such in their commit messages.
