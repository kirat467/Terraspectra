"""Step 2 - inspect the scene and run exploratory data analysis (EDA).

Writes metadata (shape, wavelengths, statistics) and EDA figures. Works on the real EMIT scene if prepared,
otherwise on Indian Pines.
"""
import glob
import hashlib
import json
import os
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.indices import ndvi as ndvi_fn
from src.scene_loader import load_scene
from src.utils import make_dirs

make_dirs("data/metadata", "reports/figures", "docs")


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---- inventory of raw files ----
rows = []
for p in glob.glob("data/raw/**/*", recursive=True):
    if os.path.isfile(p) and not p.endswith(".gitkeep"):
        mb = os.path.getsize(p) / 1e6
        rows.append({"file": p.replace("\\", "/"), "size_MB": round(mb, 2), "md5": md5(p) if mb < 500 else "skipped(large)"})
pd.DataFrame(rows).to_csv("data/metadata/raw_inventory.csv", index=False)
print(f"Raw files listed: {len(rows)}")

D = load_scene()
cube, wl, gt, good = D["cube"], D["wl"], D["gt"], D["good"]
B, H, W = cube.shape

# ---- metadata ----
meta = {
    "dataset": D["name"], "shape_BHW": [int(B), int(H), int(W)], "dtype": str(cube.dtype),
    "wavelength_min_nm": float(wl.min()), "wavelength_max_nm": float(wl.max()),
    "avg_band_spacing_nm": float(np.mean(np.diff(wl))),
    "nan_percent": round(float(np.isnan(cube).mean() * 100), 4),
    "value_min": float(np.nanmin(cube)), "value_max": float(np.nanmax(cube)), "value_mean": float(np.nanmean(cube)),
    "n_good_bands_flagged": int(good.sum()), "memory_MB": round(cube.nbytes / 1e6, 1),
}
if gt is not None:
    cl, cn = np.unique(gt, return_counts=True)
    meta["classes"] = {int(a): int(b) for a, b in zip(cl, cn)}
json.dump(meta, open("data/metadata/scene_metadata.json", "w"), indent=2)
pd.DataFrame({"band_index": np.arange(B), "wavelength_nm": wl, "good_band": good}).to_csv("data/metadata/wavelengths.csv", index=False)
print(json.dumps(meta, indent=2))

# ---- band statistics ----
flat = cube.reshape(B, -1)
stats = pd.DataFrame({"band": np.arange(B), "wavelength_nm": wl, "mean": np.nanmean(flat, axis=1), "std": np.nanstd(flat, axis=1),
                      "min": np.nanmin(flat, axis=1), "max": np.nanmax(flat, axis=1), "nan_pct": np.isnan(flat).mean(axis=1) * 100})
stats["snr_proxy"] = stats["mean"].abs() / (stats["std"] + 1e-9)
stats.to_csv("data/metadata/band_stats.csv", index=False)

# ---- figures ----
plt.figure(figsize=(9, 4))
plt.plot(wl, stats["mean"], label="mean")
plt.fill_between(wl, stats["mean"] - stats["std"], stats["mean"] + stats["std"], alpha=0.25, label="±1 std")
plt.xlabel("Wavelength (nm)"); plt.ylabel("Value"); plt.title("Mean spectrum"); plt.legend()
plt.tight_layout(); plt.savefig("reports/figures/eda_mean_spectrum.png", dpi=150); plt.close()

fig, ax = plt.subplots(2, 3, figsize=(11, 6))
for a, b in zip(ax.ravel(), np.linspace(0, B - 1, 6).astype(int)):
    v = cube[b][~np.isnan(cube[b])]
    a.hist(v, bins=60); a.set_title(f"band {b} ({wl[b]:.0f} nm)")
plt.tight_layout(); plt.savefig("reports/figures/eda_histograms.png", dpi=150); plt.close()


def nb(nm):
    return int(np.argmin(np.abs(wl - nm)))


def stretch(x):
    lo, hi = np.nanpercentile(x, (2, 98))
    return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)


rgb = np.dstack([stretch(cube[nb(650)]), stretch(cube[nb(550)]), stretch(cube[nb(470)])])
fc = np.dstack([stretch(cube[nb(850)]), stretch(cube[nb(650)]), stretch(cube[nb(550)])])
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
ax[0].imshow(np.nan_to_num(rgb)); ax[0].set_title("Approx RGB")
ax[1].imshow(np.nan_to_num(fc)); ax[1].set_title("False colour (NIR-R-G)")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig("reports/figures/eda_composites.png", dpi=150); plt.close()

nan_map = np.isnan(cube).mean(axis=0)
ndvi_img = ndvi_fn(cube, wl)
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
im0 = ax[0].imshow(nan_map, cmap="gray_r"); ax[0].set_title("NaN fraction per pixel"); plt.colorbar(im0, ax=ax[0])
im1 = ax[1].imshow(ndvi_img, cmap="RdYlGn", vmin=-0.2, vmax=1); ax[1].set_title("NDVI (quick look)"); plt.colorbar(im1, ax=ax[1])
plt.tight_layout(); plt.savefig("reports/figures/eda_nan_ndvi.png", dpi=150); plt.close()

if gt is not None:
    plt.figure(figsize=(10, 5))
    for c in np.unique(gt):
        if c != 0:
            plt.plot(wl, np.nanmean(cube[:, gt == c], axis=1), label=f"class {c}")
    plt.xlabel("Wavelength (nm)"); plt.ylabel("Mean value"); plt.title("Class-wise mean spectra")
    plt.legend(ncol=4, fontsize=7); plt.tight_layout()
    plt.savefig("reports/figures/eda_classwise_spectra.png", dpi=150); plt.close()

rng = np.random.default_rng(42)
valid = np.where(~np.isnan(flat).any(axis=0))[0]
pick = rng.choice(valid, size=min(5000, len(valid)), replace=False)
plt.figure(figsize=(6, 5))
plt.imshow(np.corrcoef(flat[:, pick]), cmap="viridis", vmin=-1, vmax=1); plt.colorbar(label="correlation")
plt.title("Band-to-band correlation"); plt.tight_layout()
plt.savefig("reports/figures/eda_band_corr.png", dpi=150); plt.close()

z = (stats["std"] - stats["std"].mean()) / (stats["std"].std() + 1e-9)
noisy = stats.loc[z.abs() > 3, "band"].tolist()
low_snr = stats.nsmallest(10, "snr_proxy")["band"].tolist()
print("Std-outlier bands:", noisy, "| 10 lowest-SNR bands:", low_snr)

with open("docs/eda_summary.md", "w", encoding="utf-8") as f:
    f.write(f"# EDA summary ({date.today()})\n\n- Dataset: {D['name']}\n- Shape (bands, H, W): {B}, {H}, {W}\n")
    f.write(f"- Wavelength range: {wl.min():.0f}-{wl.max():.0f} nm\n- NaN: {meta['nan_percent']} %\n")
    f.write(f"- Std-outlier bands: {noisy}\n- Lowest-SNR bands: {low_snr}\n- Figures: reports/figures/eda_*.png\n")
print("Step 2 done.")
