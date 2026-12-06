"""Step 4 - compare normalization methods and choose Savitzky-Golay smoothing.

Output: data/interim/smoothed_reflectance.npy (the smoothed reflectance used for indices and patches).
Note: the FINAL normalization uses statistics from the training patches only (step 6), to avoid leakage.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from scipy.signal import savgol_filter

from src.utils import make_dirs

make_dirs("reports/figures", "data/metadata", "data/interim", "docs")

if os.path.exists("data/interim/cleaned_reprojected.tif"):
    with rasterio.open("data/interim/cleaned_reprojected.tif") as s:
        cube = s.read().astype("float32")
elif os.path.exists("data/interim/cleaned_cube.npy"):
    cube = np.load("data/interim/cleaned_cube.npy").astype("float32")
else:
    raise SystemExit("Cleaned data not found. Run scripts/03_clean_and_reproject.py first.")
wl = np.load("data/interim/wavelengths_clean.npy")
B, H, W = cube.shape
print("Working cube:", cube.shape)

flat = cube.reshape(B, -1)
rng = np.random.default_rng(42)
vidx = np.where(~np.isnan(flat).any(axis=0))[0]
samp = flat[:, rng.choice(vidx, size=min(5000, len(vidx)), replace=False)]

# ---- normalization comparison (scene statistics, for exploration only) ----
mu, sd = np.nanmean(cube, axis=(1, 2), keepdims=True), np.nanstd(cube, axis=(1, 2), keepdims=True)
lo, hi = np.nanpercentile(flat, 1, axis=1)[:, None, None], np.nanpercentile(flat, 99, axis=1)[:, None, None]
z_cube = (cube - mu) / (sd + 1e-8)
m_cube = np.clip((cube - lo) / (hi - lo + 1e-8), 0, 1)
fig, ax = plt.subplots(3, 3, figsize=(12, 8))
for r, b in enumerate([int(np.argmin(np.abs(wl - w))) for w in (550, 800, 1600)]):
    for c, (name, arr) in enumerate((("raw", cube), ("z-score", z_cube), ("min-max", m_cube))):
        ax[r, c].hist(arr[b][~np.isnan(arr[b])], bins=50)
        ax[r, c].set_title(f"{name} band {b} ({wl[b]:.0f} nm)", fontsize=9)
plt.tight_layout(); plt.savefig("reports/figures/d11_normalization.png", dpi=150); plt.close()
json.dump({"methods": ["per_band_zscore", "per_band_minmax_p1_p99"], "mean_per_band": mu.ravel().tolist(),
           "std_per_band": sd.ravel().tolist(),
           "note": "Scene-level statistics for exploration. Final normalization uses TRAIN-split statistics only."},
          open("data/metadata/normalization_stats.json", "w"))


# ---- Savitzky-Golay parameter search ----
def roughness(x):
    return float(np.abs(np.diff(x, n=2, axis=0)).mean())


base_r = roughness(samp)
rows = []
for win in (5, 7, 9, 11):
    for poly in (2, 3):
        if win <= poly:
            continue
        sm = savgol_filter(samp, window_length=win, polyorder=poly, axis=0)
        rows.append({"window": win, "polyorder": poly, "roughness": roughness(sm),
                     "roughness_reduction_pct": 100 * (1 - roughness(sm) / base_r),
                     "rmse_vs_raw": float(np.sqrt(np.mean((sm - samp) ** 2)))})
res = pd.DataFrame(rows)
cand = res[res["roughness_reduction_pct"] >= 30]
best = cand.sort_values("rmse_vs_raw").iloc[0] if len(cand) else res.sort_values("roughness_reduction_pct", ascending=False).iloc[0]
WIN, POLY = int(best["window"]), int(best["polyorder"])
print(res.round(6).to_string(index=False))
print(f"Selected: window={WIN}, polyorder={POLY} (roughness -{best['roughness_reduction_pct']:.1f}%)")
res.to_csv("data/metadata/smoothing_comparison.csv", index=False)
json.dump({"savgol_window": WIN, "savgol_polyorder": POLY}, open("data/metadata/smoothing_choice.json", "w"))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for k in range(3):
    ax[k].plot(wl, samp[:, k], label="raw", alpha=0.7)
    ax[k].plot(wl, savgol_filter(samp[:, k], WIN, POLY), label=f"SG({WIN},{POLY})")
    ax[k].set_xlabel("Wavelength (nm)"); ax[k].set_title(f"pixel sample {k}")
ax[0].legend(); plt.tight_layout(); plt.savefig("reports/figures/d12_smoothing.png", dpi=150); plt.close()

nanmask = np.isnan(cube).any(axis=0)
smooth = savgol_filter(np.nan_to_num(cube, nan=0.0), WIN, POLY, axis=0).astype("float32")
smooth[:, nanmask] = np.nan
np.save("data/interim/smoothed_reflectance.npy", smooth)
print("Saved data/interim/smoothed_reflectance.npy", smooth.shape)
print("Step 4 done.")
