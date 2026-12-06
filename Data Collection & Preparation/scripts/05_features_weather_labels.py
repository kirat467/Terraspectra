"""Step 5 - vegetation indices, weather features and label alignment.

Labels come from (in this order):
  1. data/labels/field_points.csv  (columns lat,lon,label)  -> real disease/field labels
  2. data/interim/gt_reprojected.npy                          -> Indian Pines ground truth (pipeline test only)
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
import rasterio
from rasterio.transform import rowcol
from rasterio.warp import transform as warp_transform

from src.indices import compute_indices
from src.utils import make_dirs, read_json

# ===================== SETTINGS =====================
LAT, LON = 25.75, 85.0                              # study-area centre (overridden by the real scene when available)
WEATHER_START, WEATHER_END = "20250601", "20250930"  # YYYYMMDD (overridden by the real scene date when available)
MIN_CLASS_PIXELS = 50
# ====================================================

make_dirs("reports/figures", "data/metadata", "data/interim", "docs")
for p in ("data/interim/smoothed_reflectance.npy", "data/interim/wavelengths_clean.npy"):
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found. Run steps 03 and 04 first.")
refl = np.load("data/interim/smoothed_reflectance.npy").astype("float32")
wl = np.load("data/interim/wavelengths_clean.npy")
B, H, W = refl.shape
scene = read_json("data/metadata/scene_metadata.json")
is_test = "Indian" in scene.get("dataset", "")
nan_px = np.isnan(refl).any(axis=0)

real_meta = read_json("data/interim/real_scene_meta.json")
if real_meta:                                        # real scene: centre and date window come from the scene itself
    bb = real_meta["bbox_lonlat"]
    LON, LAT = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
    sd = real_meta.get("scene_date", "")
    if sd.isdigit():
        d0 = datetime.strptime(sd, "%Y%m%d")
        WEATHER_START = (d0 - timedelta(days=60)).strftime("%Y%m%d")
        WEATHER_END = min(d0 + timedelta(days=7), datetime.now() - timedelta(days=5)).strftime("%Y%m%d")
print(f"Cube {refl.shape} | location {LAT:.3f},{LON:.3f} | weather {WEATHER_START}-{WEATHER_END}")
if is_test:
    print("NOTE: Indian Pines wavelengths are approximate, so index VALUES only test the pipeline.")

# ---------------- vegetation indices ----------------
print("\n== Vegetation indices ==")
ind = compute_indices(refl, wl)
names = list(ind.keys())
skipped = [n for n in ("NDVI", "PRI", "RE_NDVI", "NDRE", "EVI", "NDWI", "SIPI") if n not in ind]
print("Computed:", names, "| skipped (wavelength not covered):", skipped)
idx_cube = np.stack([ind[n] for n in names]).astype("float32")
idx_cube[:, nan_px] = np.nan
np.save("data/interim/indices_cube.npy", idx_cube)
json.dump(names, open("data/metadata/indices_names.json", "w"))
pd.DataFrame({"index": names, "mean": [float(np.nanmean(a)) for a in idx_cube], "std": [float(np.nanstd(a)) for a in idx_cube],
              "min": [float(np.nanmin(a)) for a in idx_cube], "max": [float(np.nanmax(a)) for a in idx_cube]}
             ).to_csv("data/metadata/indices_stats.csv", index=False)

cols = 4
rows_n = (len(names) + cols - 1) // cols
fig, ax = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.8 * rows_n))
ax = np.atleast_1d(ax).ravel()
for a in ax:
    a.axis("off")
for k, nm in enumerate(names):
    lo, hi = np.nanpercentile(idx_cube[k], (2, 98))
    im = ax[k].imshow(idx_cube[k], cmap="RdYlGn", vmin=lo, vmax=hi)
    ax[k].set_title(nm); plt.colorbar(im, ax=ax[k], fraction=0.046)
plt.tight_layout(); plt.savefig("reports/figures/d13_index_maps.png", dpi=150); plt.close()

# ---------------- label alignment ----------------
print("\n== Label alignment ==")
INDIAN_PINES_NAMES = {1: "Alfalfa", 2: "Corn-notill", 3: "Corn-mintill", 4: "Corn", 5: "Grass-pasture", 6: "Grass-trees",
                      7: "Grass-pasture-mowed", 8: "Hay-windrowed", 9: "Oats", 10: "Soybean-notill", 11: "Soybean-mintill",
                      12: "Soybean-clean", 13: "Wheat", 14: "Woods", 15: "Buildings-Grass-Trees-Drives", 16: "Stone-Steel-Towers"}
labels, source = None, ""
pts_path = "data/labels/field_points.csv"
if os.path.exists(pts_path) and os.path.getsize(pts_path) > 30:
    pts = pd.read_csv(pts_path).dropna(subset=["lat", "lon", "label"])
    with rasterio.open("data/interim/cleaned_reprojected.tif") as s:
        tf, crs, hh, ww = s.transform, s.crs, s.height, s.width
    xs, ys = pts["lon"].values, pts["lat"].values
    if crs is not None and crs.to_string() != "EPSG:4326":
        xs, ys = warp_transform("EPSG:4326", crs, list(xs), list(ys))
    rr, cc = rowcol(tf, xs, ys)
    rr, cc = np.array(rr), np.array(cc)
    labels = np.zeros((hh, ww), dtype="int32")
    inb = (rr >= 0) & (rr < hh) & (cc >= 0) & (cc < ww)
    labels[rr[inb], cc[inb]] = pts["label"].values.astype(int)[inb]
    source = f"field points CSV ({int(inb.sum())} of {len(pts)} points inside the scene)"
elif os.path.exists("data/interim/gt_reprojected.npy"):
    labels = np.load("data/interim/gt_reprojected.npy").astype("int32")
    source = "Indian Pines ground truth (reprojected)"
if labels is None:
    print("No labels yet. Add data/labels/field_points.csv (lat,lon,label). Creating an empty label map.")
    labels, source = np.zeros((H, W), dtype="int32"), "EMPTY (no labels yet)"
assert labels.shape == (H, W), f"Label shape {labels.shape} != image shape {(H, W)}"

orig = np.unique(labels[labels > 0])
mapping = {int(o): i for i, o in enumerate(orig)}
aligned = np.full((H, W), -1, dtype="int32")
for o, i in mapping.items():
    aligned[labels == o] = i
lost = int(((aligned >= 0) & nan_px).sum())
aligned[nan_px] = -1
print(f"Source: {source}\nClasses: {len(mapping)} | labelled pixels: {int((aligned >= 0).sum())} | lost on invalid pixels: {lost}")

cnt = pd.Series(aligned[aligned >= 0]).value_counts().sort_index()
inv = {v: k for k, v in mapping.items()}
stats = pd.DataFrame({"new_label": cnt.index, "original_label": [inv[i] for i in cnt.index],
                      "class_name": [INDIAN_PINES_NAMES.get(inv[i], f"class_{inv[i]}") if is_test else f"class_{inv[i]}" for i in cnt.index],
                      "pixels": cnt.values, "percent": (cnt.values / max(cnt.sum(), 1) * 100).round(2)})
stats["small_class_flag"] = stats["pixels"] < MIN_CLASS_PIXELS
stats.to_csv("data/metadata/label_stats.csv", index=False)
print(stats.to_string(index=False))
np.save("data/interim/labels_aligned.npy", aligned)
json.dump({"mapping_original_to_new": mapping, "unlabeled_value": -1, "source": source},
          open("data/metadata/label_mapping.json", "w"), indent=2)

# index separability (needs labels)
if len(mapping) > 1:
    rows_f = []
    for k, nm in enumerate(names):
        means, vars_ = [], []
        for c in range(len(mapping)):
            v = idx_cube[k][(aligned == c) & ~nan_px]
            if len(v) > 5:
                means.append(v.mean()); vars_.append(v.var())
        if len(means) > 1:
            rows_f.append({"index": nm, "fisher_score": float(np.var(means) / (np.mean(vars_) + 1e-12))})
    if rows_f:
        fs = pd.DataFrame(rows_f).sort_values("fisher_score", ascending=False)
        fs.to_csv("data/metadata/indices_fisher_scores.csv", index=False)
        print("\nIndex separability (higher = separates classes better):\n", fs.round(4).to_string(index=False))

gi = int(np.argmin(np.abs(wl - 800)))
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
ax[0].imshow(refl[gi], cmap="gray"); ax[0].set_title("Image (~800 nm)")
ax[1].imshow(np.ma.masked_equal(aligned, -1), cmap="nipy_spectral"); ax[1].set_title("Aligned labels")
ax[2].imshow(refl[gi], cmap="gray"); ax[2].imshow(np.ma.masked_equal(aligned, -1), cmap="nipy_spectral", alpha=0.5)
ax[2].set_title("Overlay (alignment check)")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig("reports/figures/d15_label_alignment.png", dpi=150); plt.close()
if len(stats):
    plt.figure(figsize=(10, 4)); plt.bar(stats["new_label"].astype(str), stats["pixels"])
    plt.xlabel("class (new label)"); plt.ylabel("pixels"); plt.title("Class distribution")
    plt.tight_layout(); plt.savefig("reports/figures/d15_class_distribution.png", dpi=150); plt.close()

# ---------------- weather (NASA POWER) ----------------
print("\n== Weather (NASA POWER) ==")
params = "T2M,T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,ALLSKY_SFC_SW_DWN,WS2M"
url = ("https://power.larc.nasa.gov/api/temporal/daily/point"
       f"?parameters={params}&community=AG&longitude={LON:.4f}&latitude={LAT:.4f}&start={WEATHER_START}&end={WEATHER_END}&format=JSON")
weather = None
try:
    with urllib.request.urlopen(url, timeout=60) as r:
        data = json.loads(r.read().decode())
    weather = pd.DataFrame(data["properties"]["parameter"])
    weather.index = pd.to_datetime(weather.index, format="%Y%m%d")
    weather = weather.replace(-999, np.nan).rename(columns={
        "T2M": "temp_mean", "T2M_MAX": "temp_max", "T2M_MIN": "temp_min", "RH2M": "humidity",
        "PRECTOTCORR": "rain_mm", "ALLSKY_SFC_SW_DWN": "solar_rad", "WS2M": "wind"}).interpolate(limit=3)
except Exception as e:
    print("Weather download failed:", e, "-> skipping (no fake data is generated)")
if weather is not None and len(weather):
    weather["temp_7d"] = weather["temp_mean"].rolling(7, min_periods=3).mean()
    weather["humidity_7d"] = weather["humidity"].rolling(7, min_periods=3).mean()
    weather["rain_7d_sum"] = weather["rain_mm"].rolling(7, min_periods=3).sum()
    weather["rain_14d_sum"] = weather["rain_mm"].rolling(14, min_periods=5).sum()
    weather["favourable_day"] = ((weather["temp_mean"].between(15, 30)) & (weather["humidity"] > 80)).astype(int)
    weather["favourable_7d"] = weather["favourable_day"].rolling(7, min_periods=3).sum()
    weather["temp_range"] = weather["temp_max"] - weather["temp_min"]
    weather.index.name = "date"
    weather.to_csv("data/metadata/weather_daily.csv")
    print(f"Saved data/metadata/weather_daily.csv ({len(weather)} days)")
    fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    ax[0].plot(weather.index, weather["temp_mean"]); ax[0].set_ylabel("Temp (°C)")
    ax[1].plot(weather.index, weather["humidity"], color="tab:green"); ax[1].set_ylabel("Humidity (%)")
    ax[2].bar(weather.index, weather["rain_mm"], color="tab:blue"); ax[2].set_ylabel("Rain (mm)")
    ax[3].plot(weather.index, weather["favourable_7d"], color="tab:red"); ax[3].set_ylabel("Favourable days / 7")
    plt.tight_layout(); plt.savefig("reports/figures/d14_weather.png", dpi=150); plt.close()
print("Step 5 done.")
