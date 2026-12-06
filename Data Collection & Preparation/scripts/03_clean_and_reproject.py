"""Step 3 - cleaning, masking, gap filling, quality report and reprojection.

Input : the scene (real EMIT crop, raw EMIT file or Indian Pines)
Output: data/interim/cleaned_cube.npy, cleaned_reprojected.tif (+ gt_reprojected.npy when labels exist)
"""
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
import rasterio
import yaml
from affine import Affine
from rasterio.transform import from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy.ndimage import binary_dilation

from src.cleaning import local_noise_bands, remove_bands
from src.scene_loader import load_scene
from src.utils import make_dirs

make_dirs("reports/figures", "data/interim", "data/metadata", "docs")
cfg = yaml.safe_load(open("config/config.yaml"))
PP, MAX_NAN = cfg["preprocessing"], cfg["dataset"]["max_nan_fraction"]

D = load_scene()
cube, wl, gt, good, sensor = D["cube"], D["wl"], D["gt"], D["good"], D["sensor"]
is_real = D["name"] == "EMIT_real"
B0 = cube.shape[0]
original_cube_mean = np.nanmean(cube.reshape(B0, -1), axis=1)

# ---------------- Day-7 part: bad bands, noisy bands, masks ----------------
if np.nanmax(cube) > 2:                                   # integer reflectance -> 0..1
    cube = cube / PP["reflectance_scale"]
    original_cube_mean = original_cube_mean / PP["reflectance_scale"]
    print("Scaled by", PP["reflectance_scale"])

if sensor == "INDIAN_PINES":
    bad_water = np.array([], dtype=int)                    # water bands are already removed in this dataset
    print("Indian Pines: water-band removal skipped (already removed; wavelengths are approximate)")
else:
    in_range = np.zeros(len(wl), bool)
    for lo, hi in cfg["sensor"]["bad_band_ranges_nm"]:
        in_range |= (wl >= lo) & (wl <= hi)
    bad_water = np.where(in_range | ~good)[0]
    print("Water-absorption / flagged bands:", len(bad_water))

cube, wl_k, _ = remove_bands(cube, wl, bad_water)

rng = np.random.default_rng(42)
flat = cube.reshape(cube.shape[0], -1)
valid_px = np.where(~np.isnan(flat).any(axis=0))[0]
sample = flat[:, rng.choice(valid_px, size=min(5000, len(valid_px)), replace=False)]
noisy = local_noise_bands(sample, z=3.0)
print("Noisy bands (z>3):", len(noisy), "->", wl_k[noisy].round(0).tolist())
keep2 = np.setdiff1d(np.arange(cube.shape[0]), noisy)
cube, wl_c = cube[keep2], wl_k[keep2]

plt.figure(figsize=(10, 4))
plt.plot(wl, original_cube_mean, color="gray", label="original mean spectrum")
for b in bad_water:
    plt.axvline(wl[b], color="red", alpha=0.15)
plt.plot(wl_c, np.nanmean(cube.reshape(cube.shape[0], -1), axis=1), color="green", label="kept bands")
plt.xlabel("Wavelength (nm)"); plt.ylabel("Mean value"); plt.title("Bad band removal (red = removed)"); plt.legend()
plt.tight_layout(); plt.savefig("reports/figures/d7_bad_band_removal.png", dpi=150); plt.close()
print(f"Bands: {B0} -> {cube.shape[0]}")

H, W = cube.shape[1:]
cloud = np.zeros((H, W), bool)
shadow = np.zeros((H, W), bool)
if sensor == "EMIT" and not is_real:                       # simple brightness heuristic (the real scene already has the official mask)
    vis = np.nanmean(cube[(wl_c >= 450) & (wl_c <= 690)], axis=0)
    nir = np.nanmean(cube[(wl_c >= 800) & (wl_c <= 900)], axis=0)
    cloud = binary_dilation(np.nan_to_num(vis) > 0.30, iterations=2)
    shadow = binary_dilation(np.nan_to_num(nir, nan=1) < 0.03, iterations=1)
    cube[:, cloud | shadow] = np.nan
    print(f"Heuristic mask: cloud {cloud.mean() * 100:.2f}% | shadow {shadow.mean() * 100:.2f}%")
np.save("data/interim/mask_cloud.npy", cloud)
np.save("data/interim/mask_shadow.npy", shadow)

# ---------------- Day-8 part: gap filling and quality checks ----------------
before = cube.copy()


def fill_gaps(c, max_nan_frac):
    b, h, w = c.shape
    f = c.reshape(b, -1).copy()
    frac = np.isnan(f).mean(axis=0)
    partial = np.where((frac > 0) & (frac <= max_nan_frac))[0]
    x = np.arange(b)
    for i in partial:
        col = f[:, i]
        m = np.isnan(col)
        col[m] = np.interp(x[m], x[~m], col[~m])
    drop = frac > max_nan_frac
    f[:, drop] = np.nan
    return f.reshape(b, h, w), len(partial), int(drop.sum())


cube, n_filled, n_dropped = fill_gaps(cube, MAX_NAN)
cube = np.clip(cube, 0.0, 1.0)


def roughness(c):
    f = c.reshape(c.shape[0], -1)
    f = f[:, ~np.isnan(f).any(axis=0)][:, :5000]
    return float(np.abs(np.diff(f, n=2, axis=0)).mean())


report = {
    "bands_original": int(B0), "bands_after_cleaning": int(cube.shape[0]),
    "water_bands_removed": int(len(bad_water)), "noisy_bands_removed": int(len(noisy)),
    "nan_percent_final": round(float(np.isnan(cube).mean() * 100), 3),
    "pixels_interpolated": int(n_filled), "pixels_dropped": int(n_dropped),
    "negative_values_before_clip_pct": round(float((before < 0).sum() / before.size * 100), 4),
    "spectral_roughness": round(roughness(cube), 6),
    "value_min": float(np.nanmin(cube)), "value_max": float(np.nanmax(cube)),
}
print(json.dumps(report, indent=2))
json.dump(report, open("data/metadata/quality_report.json", "w"), indent=2)

ok = np.where(~np.isnan(cube).any(axis=0))
sel = rng.choice(len(ok[0]), size=min(8, len(ok[0])), replace=False)
plt.figure(figsize=(10, 4))
for k in sel:
    plt.plot(wl_c, cube[:, ok[0][k], ok[1][k]], alpha=0.7)
plt.xlabel("Wavelength (nm)"); plt.ylabel("Reflectance"); plt.title("Random pixel spectra after cleaning")
plt.tight_layout(); plt.savefig("reports/figures/d8_spectra_check.png", dpi=150); plt.close()

np.save("data/interim/cleaned_cube.npy", cube.astype("float32"))
np.save("data/interim/wavelengths_clean.npy", wl_c)
pd.DataFrame({"band": np.arange(len(wl_c)), "wavelength_nm": wl_c}).to_csv("data/metadata/wavelengths_clean.csv", index=False)

# ---------------- Day-9 part: reprojection ----------------
B, H, W = cube.shape
if is_real:
    m = D["meta"]
    src_crs, src_tf = "EPSG:4326", Affine(*m["transform"])
    tres = abs(src_tf.a)                                    # keep the scene's own pixel size
    print("Real EMIT scene: using its own georeference")
elif sensor == "EMIT":
    src_crs, src_tf, tres = "EPSG:32645", from_origin(500000, 2840000, 60.0, 60.0), PP["target_resolution"]
    print("NOTE: placeholder georeference (raw EMIT crop without geolocation grid)")
else:
    src_crs, src_tf, tres = "EPSG:32616", from_origin(500000, 4480000, 20.0, 20.0), PP["target_resolution"]
    print("NOTE: placeholder georeference (Indian Pines has no real coordinates; used only to test reprojection)")

src_path = "data/interim/cleaned_native.tif"
with rasterio.open(src_path, "w", driver="GTiff", height=H, width=W, count=B, dtype="float32",
                   crs=src_crs, transform=src_tf, nodata=np.nan, compress="deflate") as dst:
    dst.write(cube.astype("float32"))
    for i in range(B):
        dst.set_band_description(i + 1, f"{wl_c[i]:.1f}nm")

dst_crs = PP["target_crs"]
with rasterio.open(src_path) as src:
    dtf, dw, dh = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds, resolution=tres)
    out = np.full((B, dh, dw), np.nan, dtype="float32")
    for i in range(B):
        reproject(source=src.read(i + 1), destination=out[i], src_transform=src.transform, src_crs=src.crs,
                  dst_transform=dtf, dst_crs=dst_crs, src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)

with rasterio.open("data/interim/cleaned_reprojected.tif", "w", driver="GTiff", height=dh, width=dw, count=B, dtype="float32",
                   crs=dst_crs, transform=dtf, nodata=np.nan, compress="deflate") as dst:
    dst.write(out)
    for i in range(B):
        dst.set_band_description(i + 1, f"{wl_c[i]:.1f}nm")
print(f"Saved cleaned_reprojected.tif | CRS {dst_crs} | shape (B,H,W) = {out.shape} | pixel {tres:.6f} deg")

if gt is not None:                                          # class labels: nearest neighbour only
    gt_out = np.zeros((dh, dw), dtype="int32")
    reproject(source=gt.astype("int32"), destination=gt_out, src_transform=src_tf, src_crs=src_crs,
              dst_transform=dtf, dst_crs=dst_crs, resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
    assert gt_out.shape == out.shape[1:], "label/image shape mismatch"
    np.save("data/interim/gt_reprojected.npy", gt_out)
    gi = int(np.argmin(np.abs(wl_c - 800)))
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    ax[0].imshow(out[gi], cmap="gray"); ax[0].set_title("Reprojected image (~800 nm)")
    ax[1].imshow(out[gi], cmap="gray"); ax[1].imshow(np.ma.masked_equal(gt_out, 0), cmap="nipy_spectral", alpha=0.5)
    ax[1].set_title("Labels overlay (alignment check)")
    plt.tight_layout(); plt.savefig("reports/figures/d9_alignment_check.png", dpi=150); plt.close()
elif os.path.exists("data/interim/gt_reprojected.npy"):
    os.remove("data/interim/gt_reprojected.npy")            # stale labels from an earlier scene must not be reused

with open("docs/cleaning_summary.md", "w", encoding="utf-8") as f:
    f.write(f"# Cleaning summary ({date.today()})\n\n- Dataset: {D['name']}\n")
    for k, v in report.items():
        f.write(f"- {k}: {v}\n")
    f.write(f"- Reprojected to {dst_crs}; imagery bilinear, labels nearest-neighbour\n")
print("Step 3 done.")
