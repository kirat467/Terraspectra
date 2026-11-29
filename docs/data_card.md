# Data card: TerraSpectra simulated hyperspectral farm

## Summary
A simulated hyperspectral crop farm for developing and testing disease detection. **Every pixel is simulated.** It exists because no public dataset gives labelled hyperspectral scans of one farm over several weeks. One real scene (NASA EMIT) is used only to test the dashboard, without labels.

## Contents
| Item | Value |
|---|---|
| Size | 135 x 135 pixels, 15 m per pixel, 1,013.3 acres (field area 830.9 acres) |
| Spectrum | 200 bands, 400 to 2400 nm (about 10 nm apart) |
| Scans | 6 weekly dates: 6 Oct, 13 Oct, 20 Oct, 27 Oct, 3 Nov, 10 Nov 2026 |
| Layout | 10 fields (A1-C4) of paddy, sugarcane, ragi, maize and fallow, tracks between them, 3 ponds |
| Location | Mandya, Karnataka (12.52 N, 76.90 E), EPSG:4326, same grid as the dashboard (`frontend/public/data/farm_meta.json`) |
| Files (git-ignored, `python data/make_scene.py`) | `scenes.h5` (cubes, severity and labels per date), `scene_<date>.tif` (uint16, reflectance x 10,000) |
| Patches (`python data/make_patches.py`) | 6,180 patches of 9 x 9 pixels x 20 PCA components; train 3,984, validation 1,080, test 1,116 |

## How it was made
Leaf reflectance comes from a physical-style model (`data/spectral_simulator.py`): chlorophyll absorption in the red, the red edge near 720 nm, a near-infrared plateau, and water absorption in the shortwave infrared. Disease severity (0 to 1) shifts the red edge and chlorophyll first and greenness later. Three outbreaks grow week by week: a main one in field B2, a second in C3 and a faint one in A3. Each field has its own brightness; every pixel gets illumination and sensor noise.

## Labels
| Label | Meaning | Rule |
|---|---|---|
| 0 | healthy | severity below 0.08 |
| 1 | early stress | severity 0.08 to 0.45 (spectrum changed, nothing visible) |
| 2 | visible stress | severity 0.45 or more |
| -1 | not a crop | tracks and fallow fields |

Pixels per class, first and last scan: 13,558 / 11 / 0 on 6 Oct and 11,652 / 1,517 / 400 on 10 Nov (healthy / early / visible). Stress is rare throughout, and visible stress appears only from 27 Oct.

## Splits
By 18 x 18 pixel blocks (60/20/20), the same blocks on every date, with a 2-pixel margin so no pixel is shared between splits. PCA is fitted on training blocks only. Details in `docs/week2_data_notes.md`.

## Intended use
Developing and testing pipelines, models and the dashboard; comparing detectors with the same labels; measuring lead time and memory use.

## Not for
Claims about real farms or real accuracy. The model learns the simulator's rules, and the red edge shift that detectors find first was built into it.

## Known issues
- **Ponds are labelled as crop** in `make_scene.py`: a pond inside an outbreak counts as "visible stress" although the spectrum is water. A few dozen pixels, which also affect training labels. `make_large_scene.py` already labels water as -1; the original farm should be regenerated and the CNN run repeated.
- Only one main outbreak and 6 weeks: the test blocks hold 29 visible-stress patches, and validation holds none, so results for visible stress are uncertain (`docs/first_training_run.md`).
- PCA keeps 99.8% of variance in 3 components because the simulator mixes few processes; real scenes will need more.
- No weather, soil, crop calendar or management data.

## Real data
`scripts/real_scene_to_dashboard.py` accepts one NASA EMIT reflectance scene (285 bands, 60 m). It has no disease labels, so it supports only a relative stress map. `data/labels/field_points.csv` (field visits) is needed before any disease claim.

## Related files
`docs/anomaly_summary.json` and `docs/band_difference.csv` (which bands differ most between healthy and outbreak pixels), `docs/anomaly_table.csv` (indices per scan), `data/units.py` (pixel to acre), `data/augment.py` (noise and brightness augmentation).
