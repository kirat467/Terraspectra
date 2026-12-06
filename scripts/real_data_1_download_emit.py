"""Real data, part 1 - download one real EMIT scene and prepare an orthorectified, officially masked crop.

Needs a free NASA Earthdata login and a few GB of disk space. NOT run by run_all.py.
After this script, run steps 02-06 again: they automatically use the real scene (data/interim/real_scene_*).

Output: data/interim/real_scene_cube.npy (+ _wl, _good, _meta.json, real_scene_ortho.tif) and data/labels/README_label_area.txt
"""
import glob
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import earthaccess
import matplotlib
import numpy as np
import xarray as xr
from affine import Affine

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import make_dirs

# ===================== SETTINGS =====================
BBOX = (84.0, 25.0, 86.0, 26.5)          # (west, south, east, north)
DATE_RANGE = ("2024-01-01", "2025-12-31")
CENTER_LAT, CENTER_LON = 25.75, 85.0     # crop centre (falls back to the scene centroid if outside the scene)
CROP = 512                               # crop size in pixels (about 30 km at 60 m)
AUTO_PICK_LOWEST_CLOUD = True
SCENE_INDEX = 0                          # used only when AUTO_PICK_LOWEST_CLOUD = False
MASK_WATER = False                       # True = also mask water pixels
ARCHIVE_OLD = True                       # move test-data outputs (Indian Pines) to data/archive_previous_run
SAVE_TIF = True
# ====================================================

make_dirs("data/raw/emit_real", "data/interim", "data/metadata", "data/labels", "reports/figures")

earthaccess.login()
res = earthaccess.search_data(short_name="EMITL2ARFL", bounding_box=BBOX, temporal=DATE_RANGE, count=30)
if not res:
    raise SystemExit("No EMIT scenes found. Widen BBOX / DATE_RANGE (EMIT coverage is sparse).")


def cloud_of(r):
    """Scene cloud cover in percent (999 if unknown)."""
    try:
        return float(r["umm"].get("CloudCover"))
    except Exception:
        return 999.0


for i, r in enumerate(res):
    print(f"  [{i}] {r['umm']['GranuleUR']} | cloud: {cloud_of(r) if cloud_of(r) < 999 else 'NA'}")
k = int(np.argmin([cloud_of(r) for r in res])) if AUTO_PICK_LOWEST_CLOUD else SCENE_INDEX
granule = res[k]["umm"]["GranuleUR"]
print("Selected:", granule)

links = [lk for lk in res[k].data_links() if lk.endswith(".nc") and "UNCERT" not in lk.upper()]
print("Downloading:", [os.path.basename(lk) for lk in links], "(can be a few GB)")
earthaccess.download(links, "data/raw/emit_real")
nc = glob.glob("data/raw/emit_real/*.nc")
rfl_files = [f for f in nc if "_RFL_" in os.path.basename(f) and "UNCERT" not in f.upper()]
mask_files = [f for f in nc if "_MASK_" in os.path.basename(f)]
if not rfl_files:
    raise SystemExit("Reflectance file not found in data/raw/emit_real. The download may have failed.")
rfl_file, mask_file = rfl_files[0], (mask_files[0] if mask_files else None)
print("Reflectance:", os.path.basename(rfl_file), "| mask:", os.path.basename(mask_file) if mask_file else "NOT FOUND")

ds = xr.open_dataset(rfl_file)
loc = xr.open_dataset(rfl_file, group="location")
bp = xr.open_dataset(rfl_file, group="sensor_band_parameters")
wl = bp["wavelengths"].values.astype("float32")
good = bp["good_wavelengths"].values.astype(bool) if "good_wavelengths" in bp else np.ones(len(wl), bool)
gtf = np.array(ds.attrs["geotransform"], dtype=float)         # GDAL order: ulx, xres, xskew, uly, yskew, yres
gx = np.nan_to_num(loc["glt_x"].values, nan=0).astype("int64")
gy = np.nan_to_num(loc["glt_y"].values, nan=0).astype("int64")
valid = (gx > 0) & (gy > 0)                                   # GLT indices are 1-based, 0 = no data
Ho, Wo = gx.shape
print(f"Raw bands: {len(wl)} | ortho grid: {Ho} x {Wo} | valid ortho pixels: {valid.mean() * 100:.1f}%")

rr, cc = int(round((CENTER_LAT - gtf[3]) / gtf[5])), int(round((CENTER_LON - gtf[0]) / gtf[1]))


def window(r, c):
    """Crop window (r0, r1, c0, c1) of CROP pixels centred on (r, c) and clipped to the scene."""
    r0 = int(np.clip(r - CROP // 2, 0, max(Ho - CROP, 0)))
    c0 = int(np.clip(c - CROP // 2, 0, max(Wo - CROP, 0)))
    return r0, min(r0 + CROP, Ho), c0, min(c0 + CROP, Wo)


r0, r1, c0, c1 = window(rr, cc)
if valid[r0:r1, c0:c1].mean() < 0.2:
    vr, vc = np.where(valid)
    r0, r1, c0, c1 = window(int(vr.mean()), int(vc.mean()))
    print("Requested centre is outside the scene -> using the scene centroid")
gxw, gyw, vw = gx[r0:r1, c0:c1], gy[r0:r1, c0:c1], valid[r0:r1, c0:c1]
if vw.sum() < 1000:
    raise SystemExit("Too few valid pixels in the crop. Try another scene (SCENE_INDEX).")
Hw, Ww = r1 - r0, c1 - c0

ys, xs = gyw[vw] - 1, gxw[vw] - 1
rmin, rmax = int(ys.min()), int(ys.max())
print(f"Loading raw rows {rmin}-{rmax} ({rmax - rmin + 1} rows) ...")
slab = ds["reflectance"][rmin:rmax + 1, :, :].values.astype("float32")

bad_raw = np.zeros(slab.shape[:2], bool)
if mask_file:
    mk = xr.open_dataset(mask_file)["mask"][rmin:rmax + 1, :, :].values
    try:
        names = [str(n).lower() for n in xr.open_dataset(mask_file, group="sensor_band_parameters")["mask_bands"].values]
    except Exception:
        names = []
    use = [i for i, n in enumerate(names) if ("cloud" in n or "cirrus" in n or "spacecraft" in n or (MASK_WATER and "water" in n))]
    if not use:
        use = [0, 1, 3, 4]
        print("Mask band names not readable -> using indices 0,1,3,4 (cloud, cirrus, spacecraft, dilated cloud)")
    else:
        print("Mask flags used:", [names[i] for i in use])
    for i in use:
        bad_raw |= np.nan_to_num(mk[..., i]) > 0
else:
    print("WARNING: no mask file -> clouds are NOT masked")

yy, xx = ys - rmin, xs
vals = slab[yy, xx, :]
badp = bad_raw[yy, xx]
vals[badp] = np.nan
vals[vals <= -9990] = np.nan
out = np.full((Hw, Ww, slab.shape[2]), np.nan, dtype="float32")
out[vw] = vals
cube = np.ascontiguousarray(out.transpose(2, 0, 1))
del slab, out, vals
mid = cube.shape[0] // 2
print(f"Crop (B,H,W) {cube.shape} | masked {badp.mean() * 100:.1f}% of valid | usable pixels {np.isfinite(cube[mid]).mean() * 100:.1f}%")

x0, y0 = gtf[0] + c0 * gtf[1] + r0 * gtf[2], gtf[3] + c0 * gtf[4] + r0 * gtf[5]
tf = Affine(gtf[1], gtf[2], x0, gtf[4], gtf[5], y0)
lon_min, lon_max, lat_max, lat_min = x0, x0 + Ww * gtf[1], y0, y0 + Hw * gtf[5]

if ARCHIVE_OLD and not os.path.exists("data/interim/real_scene_cube.npy"):
    arch, moved = "data/archive_previous_run", 0
    for sub, keep in (("interim", ()), ("processed", ()), ("metadata", ("weather_daily.csv",))):
        os.makedirs(f"{arch}/{sub}", exist_ok=True)
        for p in glob.glob(f"data/{sub}/*"):
            b = os.path.basename(p)
            if b == ".gitkeep" or b in keep or b.startswith("real_scene"):
                continue
            shutil.move(p, f"{arch}/{sub}/{b}")
            moved += 1
    print(f"Archived {moved} old files to {arch}")

m = re.search(r"_(\d{8})T", granule)
scene_date = m.group(1) if m else "unknown"
np.save("data/interim/real_scene_cube.npy", cube)
np.save("data/interim/real_scene_wl.npy", wl)
np.save("data/interim/real_scene_good.npy", good)
json.dump({"granule": granule, "scene_date": scene_date, "crs": "EPSG:4326", "transform": [tf.a, tf.b, tf.c, tf.d, tf.e, tf.f],
           "shape_BHW": list(cube.shape), "bbox_lonlat": [lon_min, lat_min, lon_max, lat_max], "crop_window_rc": [r0, r1, c0, c1]},
          open("data/interim/real_scene_meta.json", "w"), indent=2)

if SAVE_TIF:
    import rasterio
    with rasterio.open("data/interim/real_scene_ortho.tif", "w", driver="GTiff", height=Hw, width=Ww, count=cube.shape[0], dtype="float32",
                       crs="EPSG:4326", transform=tf, nodata=np.nan, compress="deflate") as dst:
        dst.write(cube)
        for i in range(cube.shape[0]):
            dst.set_band_description(i + 1, f"{wl[i]:.1f}nm")


def stretch(a):
    """Contrast stretch to 0..1."""
    lo, hi = np.nanpercentile(a, (2, 98))
    return np.clip(np.nan_to_num((a - lo) / (hi - lo + 1e-9)), 0, 1)


def band(nm):
    """Index of the band closest to `nm`."""
    return int(np.argmin(np.abs(wl - nm)))


fig, ax = plt.subplots(1, 2, figsize=(12, 6))
ax[0].imshow(np.dstack([stretch(cube[band(650)]), stretch(cube[band(550)]), stretch(cube[band(470)])])); ax[0].set_title("Real EMIT scene: RGB")
ax[1].imshow(np.dstack([stretch(cube[band(850)]), stretch(cube[band(650)]), stretch(cube[band(550)])])); ax[1].set_title("False colour (NIR-R-G)")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig("reports/figures/d21_real_scene_preview.png", dpi=150); plt.close()

open("data/labels/README_label_area.txt", "w").write(
    f"Scene: {granule} (date {scene_date})\nField label points MUST fall inside this box (EPSG:4326):\n"
    f"  lon {lon_min:.5f} to {lon_max:.5f}\n  lat {lat_min:.5f} to {lat_max:.5f}\n"
    "Save labels as data/labels/field_points.csv with columns: lat,lon,label\n")
print(f"Done. Scene date {scene_date}. Label area: data/labels/README_label_area.txt")
print("Next: python scripts/real_data_2_label_helpers.py (after steps 03 and 04), then add field labels and re-run steps 05-12.")
