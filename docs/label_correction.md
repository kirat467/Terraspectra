# Label correction (Dec 12): ponds were labelled as stressed crop

**Read this before quoting any number from the Week 3 report, the final report, `docs/first_training_run.md` or the earlier `docs/ablation.json`.**

## What was wrong
`data/make_scene.py` painted three ponds as water, but `stress_labels` did not mark them as "not a crop". The third pond (x 112, y 99) lies inside the secondary outbreak, where the severity map is high, so its pixels were labelled early or visible stress. The models were partly learning to recognise water as "visible stress".

## What changed
- `pond_mask()` now defines the ponds once; `build_cube` paints them and `stress_labels` marks them -1 (nodata).
- `data/tests/test_pond_labels.py` checks that pond pixels are -1 in every scan, including the pond inside the outbreak.

## Effect on the data
| | Before | After |
|---|---|---|
| Early-stress pixels, all scans | 3,429 | 3,267 |
| Visible-stress pixels, all scans | 623 | 546 |
| Patches | 6,180 | 5,904 |
| Visible-stress patches (train / val / test) | 37 / 0 / 29 | 14 / 0 / 0 |
| Early-stress patches (train / val / test) | 168 / 75 / 71 | 134 / 75 / 12 |

Visible-stress patches fell from 66 to 14, so roughly four in five of them were centred on pond pixels. After the fix **the test blocks contain no visible-stress patch at all, and only 12 early-stress patches**, so visible-stress recall cannot be measured and early-stress numbers are very noisy.

## Re-run ablation (test blocks: 924 healthy, 12 early, 0 visible; 3 seeds for the networks)
| Model | Accuracy | Early recall | Early precision |
|---|---|---|---|
| NDVI only | 0.730 | 0.92 | 0.04 |
| 3 band indices | 0.990 | 1.00 | 0.57 |
| PCA spectrum + logistic regression | 0.998 | 1.00 | 0.86 |
| 3D-CNN | 0.998 | 1.00 | 0.84 |
| ViT | 0.991 | 0.81 | 0.66 |
| Hybrid CNN + ViT | 0.993 | 0.83 | 0.70 |

(The macro F1 in `ablation.json` averages in the empty visible class, so ignore it: 0.64 for the best models.)

## What still holds, and what does not
- **Still holds:** NDVI alone is the weakest detector (it raises many false alarms: precision 0.04). The ViT and the hybrid do not beat the 3D-CNN.
- **Does not hold:** "a logistic regression beats every neural network, most clearly on visible stress (0.76 against 0.12)". That gap came mostly from pond patches. On early stress the PCA logistic regression and the 3D-CNN are now equal within the noise of 12 test patches.
- **Does not hold:** the saved CNN's visible-stress recall of 0.276 and the 97.2% accuracy; these were measured on the old labels.
- **Not affected:** the lead-time analysis (it used three newly simulated farms whose ponds were already labelled nodata) and the tiling, memory, API and pipeline results.

## Not redone
The committed risk maps in `frontend/public/data/risk_cnn/`, `docs/cnn_run_results.json` and the model weights still come from the old labels. Rerunning `python data/run_pipeline.py --work /tmp/ts_run --publish` regenerates them (about 35 s on CPU).

## Next
Simulate a longer or stronger outbreak so visible stress has enough patches in every split, then compare the models again.
