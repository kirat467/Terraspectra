# Viva notes (whole project)

Rule: say "simulated" before any number.

**What is TerraSpectra?** A system that turns weekly hyperspectral scans of a farm into a disease risk map, a 21-day forecast and priority zones.

**Why hyperspectral?** 200 bands see stress (chlorophyll, red edge, leaf water) before it is visible. In our data NDVI alone gets macro F1 0.48; the full spectrum gets 0.87.

**Why simulated data?** Labelled real disease data is not freely available. The file formats are fixed so real data can replace it. Results on simulated data are optimistic.

**Why did logistic regression beat the neural networks?** Little data (37 visible-stress training patches) and classes almost linear after PCA, so extra capacity does not help. We report it openly; it is a fair first comparison, not a final one.

**How did you avoid leakage?** Split by 18-pixel spatial blocks (60/20/20), PCA fit on training blocks only, and a test that no pixel is shared between splits.

**What is PCA doing?** Reduces 200 correlated bands to 20 components, keeping most of the variance, so patches are small (9 x 9 x 20).

**What does 97.2% accuracy mean?** Mostly healthy pixels, so accuracy is misleading. Look at per-class recall: early 0.87, visible 0.28.

**Why is visible-stress recall low?** Tiny class, absent from validation so early stopping does not watch it, and unstable across seeds (0.12 average, 0.276 in the saved run).

**Is the 14-day lead time real?** No. It equals the head start built into the simulator. It shows the detectors can use a head start; NDVI catches fewer cases (about 75%) than the CNN or red edge (91 to 100%).

**How is risk computed?** Risk = 1 minus P(healthy), averaged over overlapping patches. The forecast is a damped trend, not a learned model.

**What is a priority zone?** Connected pixels with risk at least 0.6 covering at least 5 acres; the sliders change both limits.

**How does tiling stay exact?** Each tile has a halo of at least 8 + (stride - 1) pixels and tile and halo are multiples of the stride; then core plus halo equals the whole-scene result. A test checks it.

**What does the API do?** Serves risk maps and dates, and scores tiles of raw spectra with the trained CNN (`POST /api/predict-tile`). The dashboard falls back to bundled files if it is unreachable.

**What about the real EMIT scene?** It has no labels, so we show a relative vegetation-stress index, clearly labelled as not a disease prediction.

**What is not done?** Pond-label flaw not fixed and models not retrained; Docker image never built; no real labels; forecast is a rule.

**What would you do next?** Real labelled scans, weighted loss, longer season, severity output, learned forecaster.

**Which parts are yours?** Simulator and patches, dashboard, risk-map code, ablation, tiling, API, pipeline, Docker files, integration checks (some committed on teammates' behalf, said openly in commit messages).
