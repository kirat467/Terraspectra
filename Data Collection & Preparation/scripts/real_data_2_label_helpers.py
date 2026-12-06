"""Real data, part 2 - help to collect disease labels and check them.

1. Builds spectral zones and NDVI/PRI stress candidates, and writes field-visit points (CSV + KML for Google Earth).
   These are SCREENING points to verify in the field - they are NOT disease labels.
2. Converts polygon labels (GeoJSON / SHP / GPKG with a 'label' column) in data/labels/ to data/labels/field_points.csv.
3. Validates data/labels/field_points.csv against the scene (inside the scene, on valid pixels, enough points per class).

Run after steps 03 and 04 on the real scene. NOT run by run_all.py.
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import matplotlib
import numpy as np
import pandas as pd
import rasterio
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import make_dirs, read_json

# ===================== SETTINGS =====================
K_ZONES = 5
N_CANDIDATES = 30            # field-visit points (half stress candidates, half healthy references)
STRESS_Z = -1.5              # stress candidate = vegetation score below this z-score
MIN_POINTS_PER_CLASS = 30
# ====================================================

make_dirs("data/labels", "reports/figures")
for p in ("data/interim/cleaned_reprojected.tif", "data/interim/smoothed_reflectance.npy", "data/interim/wavelengths_clean.npy"):
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found. Run steps 03 and 04 on the real scene first.")
with rasterio.open("data/interim/cleaned_reprojected.tif") as s_:
    tf, crs = s_.transform, s_.crs
refl = np.load("data/interim/smoothed_reflectance.npy").astype("float32")
wl = np.load("data/interim/wavelengths_clean.npy")
B, H, W = refl.shape
valid = ~np.isnan(refl).any(axis=0)
real = read_json("data/interim/real_scene_meta.json")
bb = real.get("bbox_lonlat", [-180, -90, 180, 90])
rng = np.random.default_rng(42)
print(f"Grid {H}x{W} | valid pixels {valid.mean() * 100:.1f}% | CRS {crs}")


def bnd(nm):
    """Index of the band closest to `nm`."""
    return int(np.argmin(np.abs(wl - nm)))


def nd(a, b):
    """Normalized difference."""
    return (a - b) / (a + b + 1e-8)


def to_lonlat(r, c):
    """Pixel (row, col) -> (lon, lat) of the pixel centre."""
    x, y = tf * (np.asarray(c) + 0.5, np.asarray(r) + 0.5)
    if crs is not None and crs.to_string() != "EPSG:4326":
        from rasterio.warp import transform as wtf
        x, y = wtf(crs, "EPSG:4326", list(np.atleast_1d(x)), list(np.atleast_1d(y)))
    return np.atleast_1d(x), np.atleast_1d(y)


def stretch(a):
    """Contrast stretch to 0..1."""
    lo, hi = np.nanpercentile(a, (2, 98))
    return np.clip(np.nan_to_num((a - lo) / (hi - lo + 1e-9)), 0, 1)


ndvi, pri = nd(refl[bnd(800)], refl[bnd(670)]), nd(refl[bnd(531)], refl[bnd(570)])
veg = valid & (ndvi > 0.3)
if veg.sum() < 500:
    print("WARNING: little vegetation (NDVI>0.3) in this crop. Using all valid pixels.")
    veg = valid.copy()


def z(a):
    """z-score of `a` over the vegetation pixels."""
    return (a - np.nanmean(a[veg])) / (np.nanstd(a[veg]) + 1e-9)


score = (z(ndvi) + z(pri)) / 2
stress, healthy = veg & (score < STRESS_Z), veg & (score > 0)
print(f"Vegetation pixels {veg.sum()} | stress candidates {stress.sum()} | healthy references {healthy.sum()}")

Xv = refl[:, valid].T
samp = Xv[rng.choice(len(Xv), size=min(20000, len(Xv)), replace=False)]
pca = PCA(n_components=min(10, B)).fit(samp)
km = KMeans(n_clusters=K_ZONES, n_init=10, random_state=42).fit(pca.transform(samp))
zones = np.full((H, W), -1, dtype="int16")
zones[valid] = km.predict(pca.transform(Xv))
del Xv


def pick(mask, n, min_dist=8):
    """Choose up to n pixels of `mask`, at least `min_dist` pixels apart."""
    rr, cc = np.where(mask)
    chosen = []
    for k in rng.permutation(len(rr)):
        r, c = int(rr[k]), int(cc[k])
        if all((r - a) ** 2 + (c - b) ** 2 >= min_dist ** 2 for a, b in chosen):
            chosen.append((r, c))
            if len(chosen) >= n:
                break
    return chosen


nh = N_CANDIDATES // 2
cand = [("stress_candidate", r, c) for r, c in pick(stress, nh)] + [("healthy_reference", r, c) for r, c in pick(healthy, N_CANDIDATES - nh)]
rows = []
for i, (t, r, c) in enumerate(cand, 1):
    lon, lat = to_lonlat(r, c)
    rows.append({"id": i, "lat": round(float(lat[0]), 6), "lon": round(float(lon[0]), 6), "type": t, "veg_score_z": round(float(score[r, c]), 2),
                 "ndvi": round(float(ndvi[r, c]), 3), "zone": int(zones[r, c]), "row": r, "col": c,
                 "note": "VERIFY IN FIELD - screening point, NOT a disease label"})
cand_df = pd.DataFrame(rows)
cand_df.to_csv("data/labels/field_visit_candidates.csv", index=False)
with open("data/labels/field_visit_candidates.kml", "w", encoding="utf-8") as f:
    f.write('<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document>\n')
    for r in rows:
        f.write(f'<Placemark><name>{r["id"]}_{r["type"]}</name><description>NDVI {r["ndvi"]}, z {r["veg_score_z"]}. Verify in field.</description>'
                f'<Point><coordinates>{r["lon"]},{r["lat"]},0</coordinates></Point></Placemark>\n')
    f.write("</Document></kml>\n")
print(f"Saved {len(rows)} field-visit points -> data/labels/field_visit_candidates.csv / .kml")

rgb = np.dstack([stretch(refl[bnd(650)]), stretch(refl[bnd(550)]), stretch(refl[bnd(470)])])
fig, ax = plt.subplots(1, 3, figsize=(17, 6))
ax[0].imshow(rgb); ax[0].set_title("RGB")
ax[1].imshow(np.ma.masked_equal(zones, -1), cmap="tab10"); ax[1].set_title(f"Spectral zones (k={K_ZONES}) - NOT disease classes")
ax[2].imshow(rgb); ax[2].imshow(np.ma.masked_where(~stress, stress), cmap="autumn", alpha=0.6)
for t, col in (("stress_candidate", "red"), ("healthy_reference", "cyan")):
    d = cand_df[cand_df["type"] == t]
    ax[2].scatter(d["col"], d["row"], s=25, c=col, edgecolors="k", label=t)
ax[2].legend(fontsize=7); ax[2].set_title("Stress candidates + field-visit points")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig("reports/figures/d22_zones_and_stress.png", dpi=150); plt.close()

# ---- polygons -> field_points.csv ----
pts_path = "data/labels/field_points.csv"
geo = [p for ext in ("geojson", "gpkg", "shp") for p in glob.glob(f"data/labels/*.{ext}")]
if geo and not (os.path.exists(pts_path) and os.path.getsize(pts_path) > 30):
    print("Polygon label file found:", geo[0])
    try:
        import geopandas as gpd
        from rasterio.features import rasterize
        gdf = gpd.read_file(geo[0]).to_crs(crs)
        col = next((c for c in ("label", "class", "disease", "Label", "Class", "Disease") if c in gdf.columns), None)
        if col is None:
            print("Need a column named label/class/disease. Found:", list(gdf.columns))
        else:
            vals = gdf[col]
            if vals.dtype == object:
                mapping = {c: i + 1 for i, c in enumerate(sorted(vals.astype(str).unique()))}
                ids = vals.astype(str).map(mapping)
                json.dump(mapping, open("data/labels/label_text_mapping.json", "w"), indent=2)
                print("Text labels mapped:", mapping)
            else:
                ids = vals.astype(int)
            ras = rasterize([(g, int(v)) for g, v in zip(gdf.geometry, ids) if g is not None and not g.is_empty],
                            out_shape=(H, W), transform=tf, fill=0, dtype="int32")
            out_rows = []
            for cl in np.unique(ras[ras > 0]):
                rr, cc = np.where(ras == cl)
                if len(rr) > 3000:
                    sel = rng.choice(len(rr), 3000, replace=False)
                    rr, cc = rr[sel], cc[sel]
                lon, lat = to_lonlat(rr, cc)
                out_rows += [{"lat": a, "lon": b, "label": int(cl)} for a, b in zip(lat, lon)]
            pd.DataFrame(out_rows).to_csv(pts_path, index=False)
            print(f"Converted polygons -> {pts_path} ({len(out_rows)} points)")
    except ImportError:
        print("Install geopandas to read polygon files: pip install geopandas")
    except Exception as e:
        print("Polygon conversion failed:", e)

# ---- validate field_points.csv ----
if os.path.exists(pts_path) and os.path.getsize(pts_path) > 30:
    print("\n== Validating", pts_path, "==")
    df = pd.read_csv(pts_path)
    if not {"lat", "lon", "label"}.issubset(df.columns):
        print("ERROR: the CSV needs the columns lat,lon,label. Found:", list(df.columns))
    else:
        df = df.dropna(subset=["lat", "lon", "label"])
        inside = df["lon"].between(bb[0], bb[2]) & df["lat"].between(bb[1], bb[3])
        print(f"Points: {len(df)} | inside the scene box: {int(inside.sum())} | outside: {int((~inside).sum())}")
        d2 = df[inside].copy()
        if len(d2):
            xs, ys = d2["lon"].values, d2["lat"].values
            if crs is not None and crs.to_string() != "EPSG:4326":
                from rasterio.warp import transform as wtf
                xs, ys = wtf("EPSG:4326", crs, list(xs), list(ys))
            rr, cc = rasterio.transform.rowcol(tf, xs, ys)
            rr, cc = np.array(rr), np.array(cc)
            inb = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
            ok_px = np.zeros(len(d2), bool)
            ok_px[inb] = valid[rr[inb], cc[inb]]
            print(f"On valid (not cloud/masked) pixels: {int(ok_px.sum())} of {len(d2)}")
            d2 = d2[ok_px]
        cnt = d2["label"].value_counts().sort_index()
        print("Usable points per class:\n", cnt.to_string() if len(cnt) else "none")
        if (cnt >= MIN_POINTS_PER_CLASS).sum() >= 2:
            print(f"Labels OK. Now re-run steps 05-12 (python scripts/run_all.py --start 5).")
        else:
            print(f"NOT ENOUGH labels yet: need at least 2 classes with >= {MIN_POINTS_PER_CLASS} usable points each.")
else:
    print("\nNo labels yet. Give data/labels/field_visit_candidates.kml to the person who can verify fields, then save the "
          "result as data/labels/field_points.csv (lat,lon,label).")
