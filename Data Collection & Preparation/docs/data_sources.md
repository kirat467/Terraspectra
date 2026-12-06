# Data sources

| Source | Type | Resolution | Access | Used in this project |
|---|---|---|---|---|
| NASA EMIT (L2A reflectance + mask) | Hyperspectral, ~285 bands, 380-2500 nm | ~60 m | Free, NASA Earthdata login | `real_data_1_download_emit.py` |
| DLR EnMAP | Hyperspectral, ~224 bands | 30 m | Free, registration | candidate sensor (not downloaded) |
| ASI PRISMA | Hyperspectral, ~240 bands | 30 m | Free, registration | candidate sensor (not downloaded) |
| DLR DESIS | Hyperspectral | 30 m | Free, registration | candidate sensor (not downloaded) |
| USGS Hyperion (archive) | Hyperspectral | 30 m | EarthExplorer | candidate sensor (not downloaded) |
| Indian Pines (AVIRIS) | Benchmark, 200 bands, 16 crop classes | 20 m | Public | pipeline testing only |
| Sentinel-2 L2A (Microsoft Planetary Computer) | Multispectral (NDVI) | 10 m | Free, no login | `09_ndvi_timeseries.py` |
| NASA POWER | Daily weather | ~0.5 degree | Free API | steps 5 and 9 |

Disease labels are the critical missing ingredient: public benchmarks such as Indian Pines classify crop types, not diseases.
Real labels must come from field observations (location, date, disease or healthy), supplied as `data/labels/field_points.csv`.
