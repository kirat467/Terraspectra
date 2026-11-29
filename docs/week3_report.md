# Week 3 report (Nov 24 to 30): spectral anomalies, model ablation and dashboard states

## What was added
| Area | Piece | File |
|---|---|---|
| Data | Healthy vs outbreak difference per band, anomaly table, spectral signals export | `data/anomaly_export.py`, `docs/anomaly_*.csv/json`, `docs/band_difference.csv` |
| Data | Pixel to acre conversion with tests | `data/units.py` |
| Data | Noise, brightness and band-dropout augmentation | `data/augment.py` |
| Data | Data card | `docs/data_card.md` |
| Model | Hybrid 3D-CNN + transformer (forward pass, tests) | `ml/src/model_hybrid.py` |
| Model | Ablation: NDVI vs 3D-CNN vs ViT vs hybrid | `ml/src/ablation.py`, `docs/ablation.json`, `docs/figures/ablation.png` |
| Frontend | Trained model's maps and real spectral signals in the dashboard (`?risk=cnn`) | `frontend/src/App.jsx`, `frontend/public/data/risk_cnn/` |
| Frontend | Loading, error (with Try again and the exact failing file) and invalid-file states | `frontend/src/App.jsx`, `styles.css` |

## Which bands change
At the last scan, 350 visibly stressed pixels against 11,621 never-stressed ones (ponds excluded). Average absolute relative difference by region: chlorophyll absorption (500-680 nm) 99%, red edge (680-780 nm) 50%, near-infrared plateau 16%, leaf-water windows 7%. Six of the ten most different bands lie between 630 and 690 nm (red chlorophyll absorption); the other four are at 1928 to 1958 nm, in the strong water absorption band, where reflectance is tiny so small changes look large in percent. Over the six scans the outbreak's NDVI falls from 0.82 to 0.50, its red edge position from 718.5 to 709.6 nm and its leaf water index (R860/R1650) from 1.57 to 1.28, while healthy crop stays flat. These curves are what the sidebar's "Spectral signals" chart now shows. Caveat: they come from the simulator's leaf model, so they say how the simulator behaves.

## Ablation (test blocks, 1,016 healthy / 71 early / 29 visible patches)
Same patches, split, standardisation and oversampling for every model. Neural networks: 3 seeds, mean and spread.

| Model | Parameters | Macro F1 | Early-stress recall | Visible-stress recall | Accuracy |
|---|---|---|---|---|---|
| NDVI only (logistic regression) | 6 | 0.48 | 0.15 | 0.21 | 0.920 |
| 3 band indices (logistic regression) | 12 | 0.73 | 0.78 | 0.38 | 0.962 |
| PCA spectrum, centre pixel (logistic regression) | 63 | **0.87** | 0.90 | **0.76** | **0.980** |
| 3D-CNN | 3.7 thousand | 0.65 +/- 0.04 | 0.85 +/- 0.04 | 0.12 +/- 0.07 | 0.967 |
| ViT (20 band tokens) | 1.2 million | 0.54 +/- 0.01 | 0.65 +/- 0.07 | 0.05 +/- 0.04 | 0.938 |
| Hybrid CNN + ViT | 22 thousand | 0.59 +/- 0.03 | 0.80 +/- 0.04 | 0.03 +/- 0.03 | 0.961 |

What it says:
- **NDVI alone is the weakest**: it finds 15% of early-stress patches. Several bands matter, which is the case for hyperspectral data.
- **A plain logistic regression on the 20 PCA components beats every neural network here**, most clearly on visible stress (0.76 against at most 0.12). The data is small (37 visible-stress training patches) and nearly linear in PCA space, so the extra capacity does not pay off.
- **The ViT and the hybrid did not beat the 3D-CNN.** All three networks miss most visible-stress patches, because that class is tiny in training and absent from validation, so early stopping never watches it.

Fairness notes: the networks use one recipe (Adam, early stopping on validation loss, no tuning), the logistic models also use balanced class weights on top of the oversampling, and 29 visible-stress test patches mean one more correct patch moves recall by 3.4 points. A tuned network, weighted loss or a longer simulated season could change the ranking; this is a first comparison, not a final one. Note: the 3D-CNN in this table averages three seeds (visible recall 0.12) while the single run in `docs/first_training_run.md` found 0.276, which shows how unstable that class is.

## Dashboard
`?risk=cnn` shows the trained 3D-CNN's risk maps with the real signals from the export (`docs/screenshots/10_cnn_risk_with_signals.png`). The map shows the over-confidence already noted: field A3, with only early stress, is as red as B2. If a file is missing or malformed the page now says which file and offers Try again (`docs/screenshots/11_error_state_retry.png`).

## Next
Fix the pond labels in `make_scene.py` and repeat the training; try a weighted loss and a longer simulated season; a severity output so the map shows how bad, not only whether; the API and tiling planned for Week 4.
