"""Step 9 - Sentinel-2 NDVI time series + weather -> forecasting table (needs internet, no login).

* Reads NDVI for a small study box from Microsoft Planetary Computer (only the needed window, not whole images).
* Removes cloud, shadow, snow and water pixels with the scene classification layer (SCL).
* Splits the box into GRID x GRID cells -> one NDVI series per cell.
* Adds backward-looking NASA POWER weather features and builds the forecasting table with a temporal split.
Targets are NDVI-change stress PROXIES, not disease labels.
"""
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import planetary_computer as pc
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

from src.forecast_table import build_table, weather_features
from src.utils import make_dirs, read_json

# ===================== SETTINGS =====================
DATE_START, DATE_END = "2025-11-01", "2026-04-30"      # crop season (YYYY-MM-DD)
AOI_KM = 10                                            # study box size (km)
GRID = 5                                               # GRID x GRID cells
PIX = 250                                              # pixels per side when reading the box (divisible by GRID)
MAX_CLOUD = 40                                         # scene cloud-cover filter (%)
MAX_SCENES = 40
MIN_VALID_FRAC = 0.30                                  # a cell needs this fraction of clear pixels on a date
DROP_THRESH = 0.10                                     # next-observation NDVI drop larger than this = stress proxy
CENTER_LAT, CENTER_LON = 25.75, 85.0                   # used when no real EMIT scene exists
# ====================================================

assert PIX % GRID == 0, "PIX must be divisible by GRID"
make_dirs("data/processed", "data/metadata", "reports/figures", "docs")

lat0, lon0 = CENTER_LAT, CENTER_LON
real = read_json("data/interim/real_scene_meta.json")
if real:
    bb = real["bbox_lonlat"]
    lon0, lat0 = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
dlat = (AOI_KM / 2) / 111.0
dlon = (AOI_KM / 2) / (111.0 * np.cos(np.radians(lat0)))
aoi = [lon0 - dlon, lat0 - dlat, lon0 + dlon, lat0 + dlat]
print("Study box (lon/lat):", [round(v, 4) for v in aoi], "|", DATE_START, "->", DATE_END)

cat = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
items = list(cat.search(collections=["sentinel-2-l2a"], bbox=aoi, datetime=f"{DATE_START}/{DATE_END}",
                        query={"eo:cloud_cover": {"lt": MAX_CLOUD}}).items())
items = [it for it in items if it.bbox and it.bbox[0] <= aoi[0] and it.bbox[1] <= aoi[1] and it.bbox[2] >= aoi[2] and it.bbox[3] >= aoi[3]]
best = {}
for it in items:                                        # one scene per date: lowest cloud cover
    d = it.datetime.date()
    if d not in best or it.properties.get("eo:cloud_cover", 100) < best[d].properties.get("eo:cloud_cover", 100):
        best[d] = it
items = [best[d] for d in sorted(best)]
print("Scenes fully covering the box (one per date):", len(items))
if len(items) < 8:
    raise SystemExit("Too few scenes (need at least 8). Widen the dates, raise MAX_CLOUD or increase AOI_KM.")
if len(items) > MAX_SCENES:
    items = [items[i] for i in np.linspace(0, len(items) - 1, MAX_SCENES).astype(int)]


def read_window(href, shape, resampling):
    """Read the study box from a cloud-optimised GeoTIFF at the requested pixel shape."""
    with rasterio.open(href) as src:
        l, b, r, t = transform_bounds("EPSG:4326", src.crs, *aoi, densify_pts=21)
        w = from_bounds(l, b, r, t, transform=src.transform)
        win = Window(int(round(w.col_off)), int(round(w.row_off)), max(1, int(round(w.width))), max(1, int(round(w.height))))
        if win.col_off < 0 or win.row_off < 0 or win.col_off + win.width > src.width or win.row_off + win.height > src.height:
            raise ValueError("box outside this tile")
        return src.read(1, window=win, out_shape=shape, resampling=resampling).astype("float32")


S, rows = PIX // GRID, []
for n, it in enumerate(items, 1):
    d = it.datetime.date()
    try:
        sit = pc.sign(it)
        b04 = read_window(sit.assets["B04"].href, (PIX, PIX), Resampling.average)
        b08 = read_window(sit.assets["B08"].href, (PIX, PIX), Resampling.average)
        scl = read_window(sit.assets["SCL"].href, (PIX, PIX), Resampling.nearest)
    except Exception as e:
        print(f"  [{n}/{len(items)}] {d} skipped: {str(e)[:80]}")
        continue
    off = 1000.0 if float(str(it.properties.get("s2:processing_baseline", "04.00"))) >= 4.0 else 0.0   # offset since baseline 04.00
    red, nir = (b04 - off) / 10000.0, (b08 - off) / 10000.0
    ndvi = np.clip((nir - red) / (nir + red + 1e-8), -1, 1)
    good = np.isin(scl, [4, 5]) & (b04 > 0) & (b08 > 0)          # vegetation / bare soil only
    ndvi = np.where(good, ndvi, np.nan)
    kept = 0
    for gr in range(GRID):
        for gc in range(GRID):
            blk = ndvi[gr * S:(gr + 1) * S, gc * S:(gc + 1) * S]
            vf = float(np.isfinite(blk).mean())
            if vf >= MIN_VALID_FRAC:
                kept += 1
                rows.append({"date": pd.Timestamp(d), "cell": gr * GRID + gc, "row": gr, "col": gc, "ndvi": float(np.nanmean(blk)),
                             "ndvi_std": float(np.nanstd(blk)), "valid_frac": vf, "scene_cloud": it.properties.get("eo:cloud_cover")})
    print(f"  [{n}/{len(items)}] {d} clear pixels {good.mean() * 100:.0f}% | cells with data {kept}/{GRID * GRID}")

obs = pd.DataFrame(rows)
if obs.empty:
    raise SystemExit("No usable observations. Check the connection to planetarycomputer.microsoft.com.")
obs.to_csv("data/processed/ndvi_timeseries_long.csv", index=False)
print(f"Observations: {len(obs)} | dates: {obs['date'].nunique()} | cells: {obs['cell'].nunique()}")

# ---- weather (NASA POWER) ----
w_start = (datetime.strptime(DATE_START, "%Y-%m-%d") - timedelta(days=21)).strftime("%Y%m%d")
w_end = min(datetime.strptime(DATE_END, "%Y-%m-%d"), datetime.now() - timedelta(days=5)).strftime("%Y%m%d")
url = ("https://power.larc.nasa.gov/api/temporal/daily/point?parameters=T2M,T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,ALLSKY_SFC_SW_DWN"
       f"&community=AG&longitude={lon0:.4f}&latitude={lat0:.4f}&start={w_start}&end={w_end}&format=JSON")
weather, wf = None, None
try:
    with urllib.request.urlopen(url, timeout=90) as r:
        weather = pd.DataFrame(json.loads(r.read().decode())["properties"]["parameter"])
    weather.index = pd.to_datetime(weather.index, format="%Y%m%d")
    weather = weather.replace(-999, np.nan).rename(columns={"T2M": "temp_mean", "T2M_MAX": "temp_max", "T2M_MIN": "temp_min", "RH2M": "humidity",
                                                            "PRECTOTCORR": "rain_mm", "ALLSKY_SFC_SW_DWN": "solar_rad"}).interpolate(limit=3)
    wf = weather_features(weather)
    weather.to_csv("data/metadata/weather_daily_timeseries.csv", index_label="date")
    print(f"Weather days: {len(weather)}")
except Exception as e:
    print("Weather download failed:", e, "-> continuing WITHOUT weather features (no fake data)")

tab = build_table(obs, wf, DROP_THRESH)
tab.to_csv("data/processed/forecasting_table.csv", index=False)
print(f"Forecasting table: {len(tab)} rows | split {tab['split'].value_counts().to_dict()} | "
      f"stress-proxy rate {tab['target_drop'].mean() * 100:.1f}%")

piv = obs.pivot_table(index="date", columns="cell", values="ndvi")
fig, ax = plt.subplots(figsize=(11, 4.8))
for c in piv.columns:
    ax.plot(piv.index, piv[c], color="tab:green", alpha=0.25, lw=1)
ax.plot(piv.index, piv.mean(axis=1), color="darkgreen", lw=2.5, label="mean of cells")
ax.set_ylabel("NDVI"); ax.set_title("Sentinel-2 NDVI per grid cell (clear pixels only)"); ax.legend(loc="upper left")
if weather is not None:
    ax2 = ax.twinx()
    ws = weather[(weather.index >= pd.Timestamp(DATE_START)) & (weather.index <= pd.Timestamp(DATE_END))]
    ax2.bar(ws.index, ws["rain_mm"], color="tab:blue", alpha=0.35, width=1.0); ax2.set_ylabel("Rain (mm/day)")
plt.tight_layout(); plt.savefig("reports/figures/d26_ndvi_timeseries.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(11, 5))
plt.colorbar(ax.imshow(piv.T.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=0.9), label="NDVI")
ax.set_ylabel("cell"); ax.set_xlabel("observation"); ax.set_title("NDVI by cell and date (white = cloud / no data)")
plt.tight_layout(); plt.savefig("reports/figures/d26_ndvi_heatmap.png", dpi=150); plt.close()

json.dump({"aoi_lonlat": aoi, "date_range": [DATE_START, DATE_END], "scenes_used": int(obs["date"].nunique()),
           "observations": int(len(obs)), "table_rows": int(len(tab)), "split_counts": tab["split"].value_counts().to_dict(),
           "drop_threshold": DROP_THRESH, "target_note": "target_delta/target_drop are NDVI-change proxies, NOT disease labels"},
          open("data/metadata/timeseries_summary.json", "w"), indent=2, default=str)
print("Step 9 done.")
