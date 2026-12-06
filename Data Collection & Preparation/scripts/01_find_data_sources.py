"""Step 1 - find hyperspectral data and prepare the Indian Pines benchmark.

* Searches NASA EMIT scenes for the study area (needs a free NASA Earthdata login).
* Downloads the Indian Pines benchmark (crop classes, NOT disease labels). It is used only to test the pipeline.

Usage: python scripts/01_find_data_sources.py [--skip-search]
"""
import csv
import os
import sys
import urllib.request
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio

from src.utils import make_dirs

# ===================== SETTINGS =====================
BBOX = (84.0, 25.0, 86.0, 26.5)          # (west, south, east, north) of the study area
DATE_RANGE = ("2024-01-01", "2025-12-31")
# ====================================================

make_dirs("docs", "data/raw/indian_pines", "data/interim", "reports/figures")


def log_source(name, n_scenes, note):
    path = "docs/source_log.csv"
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "source", "n_scenes", "note"])
        w.writerow([date.today(), name, n_scenes, note])


print("Where to register (free): NASA Earthdata (EMIT), DLR EOWEB (EnMAP, DESIS), ASI (PRISMA), USGS EarthExplorer (Hyperion)")

if "--skip-search" not in sys.argv:
    try:
        import earthaccess
        earthaccess.login()
        results = earthaccess.search_data(short_name="EMITL2ARFL", bounding_box=BBOX, temporal=DATE_RANGE, count=20)
        names = [r["umm"]["GranuleUR"] for r in results]
        print("EMIT scenes found:", len(names))
        with open("docs/emit_scenes_found.txt", "w") as f:
            f.write("\n".join(names))
        log_source("EMIT L2A", len(names), f"bbox={BBOX}, dates={DATE_RANGE}")
    except Exception as e:
        print("EMIT search skipped:", e)
        log_source("EMIT L2A", "NA", f"search failed: {e}")

files = {
    "Indian_pines_corrected.mat": "http://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat",
    "Indian_pines_gt.mat": "http://www.ehu.eus/ccwintco/uploads/c/c4/Indian_pines_gt.mat",
}
ok = True
for name, url in files.items():
    path = f"data/raw/indian_pines/{name}"
    if not os.path.exists(path):
        try:
            print("Downloading", name)
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            ok = False
            print("Download failed:", name, e, "-> download it manually into data/raw/indian_pines/")

if ok:
    cube = sio.loadmat("data/raw/indian_pines/Indian_pines_corrected.mat")["indian_pines_corrected"]
    gt = sio.loadmat("data/raw/indian_pines/Indian_pines_gt.mat")["indian_pines_gt"]
    classes, counts = np.unique(gt, return_counts=True)
    print("Cube (H,W,B):", cube.shape, "| pixels per class:", dict(zip(classes.tolist(), counts.tolist())))
    cube = np.transpose(cube, (2, 0, 1)).astype("float32")           # (B,H,W)
    np.save("data/interim/indian_pines_cube.npy", cube)
    np.save("data/interim/indian_pines_gt.npy", gt.astype("int32"))
    plt.figure(figsize=(9, 5))
    for c in classes:
        if c != 0:
            plt.plot(cube[:, gt == c].mean(axis=1), label=f"class {c}")
    plt.xlabel("Band index"); plt.ylabel("Mean value"); plt.title("Indian Pines: class-wise mean spectra")
    plt.legend(ncol=4, fontsize=7); plt.tight_layout()
    plt.savefig("reports/figures/indian_pines_spectra.png", dpi=150)
    plt.close()
    log_source("Indian Pines", 1, "benchmark for pipeline testing, 200 bands")
print("Step 1 done.")
