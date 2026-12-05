# The pipeline in one command

`python data/run_pipeline.py --work /tmp/ts_run` goes from nothing to dashboard files in about 90 seconds on a CPU (measured: scene 5 s, patches 3 s, training 73 s, maps 2 s, signals 0.4 s).

| Stage | Script | Writes (under `--work`) |
|---|---|---|
| scene | `data/make_scene.py` | `generated/scenes.h5`, 6 weekly 135 x 135 x 200 scans with severity and labels |
| patches | `data/make_patches.py` | `generated/patches.npz` (9 x 9 x 20 patches, block split, PCA), PCA figure |
| train | `ml/src/train_on_scenes.py` | `model/model.pth`, `docs/cnn_run_results.json`, loss curve |
| maps | `scripts/cnn_to_dashboard.py` | `dashboard/risk_cnn/risk_<date>.json` and `risk_index.json` |
| signals | `data/anomaly_export.py` | spectral signals added to `risk_index.json`, `docs/anomaly_*.csv`, `band_difference.csv` |
| check | `run_pipeline.validate_outputs` | nothing; fails if the dashboard contract is broken |

## Options
- `--from train` redoes one stage and everything after it; earlier outputs are reused. `--only check` validates what is there.
- `--dry-run` prints the exact commands. `--epochs`, `--stride` change training length and map resolution.
- `--publish` copies the finished maps into `frontend/public/data/risk_cnn/`. Without it nothing outside `--work` is changed.
- Add `data/pipeline_run/` to `.gitignore` if you use the default `--work`.

## What the check verifies
Every date in `risk_index.json` has a file with the same date; each risk grid is rows x cols and matches the farm's grid; values lie between 0 and 1 (null for non-crop); bounds, summary, zones and horizon are present; every spectral signal has one value per date. The first failure ends the run with a message that names the file.

## Reproducibility
Running the whole pipeline from scratch reproduced the committed results exactly (test accuracy 0.9722; recall healthy 0.999, early 0.873, visible 0.276), because every stage is seeded.

## Limits
The pipeline starts from the simulated farm; it does not read the real EMIT scene (`scripts/real_scene_to_dashboard.py` does that, without training). Training uses one seed and one split. Retraining overwrites nothing outside `--work`.
