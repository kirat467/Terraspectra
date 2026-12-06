"""Step 12 - build the handover zip for the modeling team and write a SHA-256 manifest of the final files."""
import glob
import hashlib
import json
import os
import sys
import zipfile
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from src.utils import make_dirs, read_json

make_dirs("outputs", "docs")
scene = read_json("data/metadata/scene_metadata.json")
dsm = read_json("data/metadata/dataset_metadata.json")
n_p = dsm.get("n_patches", {})

with open("handover/README_handover.md", "w", encoding="utf-8") as f:
    f.write(f"""# TerraSpectra dataset handover ({date.today()})

Source data: {scene.get('dataset', 'unknown')}{' (benchmark used to test the pipeline)' if 'Indian' in scene.get('dataset', '') else ''}
Patches per split: train {n_p.get('train')}, val {n_p.get('val')}, test {n_p.get('test')} | patch {dsm.get('patch_size')}x{dsm.get('patch_size')} | bands {dsm.get('bands')}

Quick start: `python load_example.py` (hyperspectral) and `python load_forecasting_example.py` (forecasting, if included).

Rules
- Keep the provided spatial split; do not re-split randomly (neighbouring patches would leak information).
- Use `valid_mask` and ignore `y_pixel == -1`.
- Normalization is already applied with TRAIN statistics (normalization_train_stats.npz). Never recompute it on val/test.
- For class imbalance use class_weights.json or train_oversampled_idx.npy.
- Forecasting targets are NDVI-change stress proxies, not disease labels.

Details: data_dictionary.md, dataset_card.md, preprocessing_report.md
""")

pack = {
    "data/processed/terraspectra_dataset.h5": "terraspectra_dataset.h5",
    "data/processed/class_weights.json": "class_weights.json",
    "data/processed/split_indices.json": "split_indices.json",
    "data/processed/normalization_train_stats.npz": "normalization_train_stats.npz",
    "data/processed/train_oversampled_idx.npy": "train_oversampled_idx.npy",
    "data/metadata/dataset_metadata.json": "dataset_metadata.json",
    "data/metadata/weather_daily.csv": "weather_daily.csv",
    "docs/data_dictionary.md": "data_dictionary.md",
    "docs/dataset_card.md": "dataset_card.md",
    "reports/preprocessing_report.md": "preprocessing_report.md",
    "handover/load_example.py": "load_example.py",
    "handover/README_handover.md": "README_handover.md",
    "data/processed/forecasting_table.csv": "forecasting_table.csv",
    "data/processed/ndvi_timeseries_long.csv": "ndvi_timeseries_long.csv",
    "data/metadata/weather_daily_timeseries.csv": "weather_daily_timeseries.csv",
    "data/metadata/forecast_results.csv": "forecast_results.csv",
    "data/metadata/forecast_cv.csv": "forecast_cv.csv",
    "docs/forecast_baselines.md": "forecast_baselines.md",
    "handover/load_forecasting_example.py": "load_forecasting_example.py",
    "reports/TerraSpectra_Project_Report.docx": "TerraSpectra_Project_Report.docx",
    "reports/TerraSpectra_DataPrep_Section.pptx": "TerraSpectra_DataPrep_Section.pptx",
}
zp = "outputs/TerraSpectra_Dataset_Handover.zip"
added = 0
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for src, arc in pack.items():
        if os.path.exists(src):
            z.write(src, f"TerraSpectra_Handover/{arc}")
            added += 1
print(f"Saved {zp}: {added} files, {os.path.getsize(zp) / 1e6:.1f} MB")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


files = []
for pat in ("data/processed/*.h5", "data/processed/*.json", "data/processed/*.npz", "data/processed/*.npy", "data/processed/*.csv",
            "data/metadata/*.json", "data/metadata/*.csv", "outputs/*.zip"):
    files += glob.glob(pat)
json.dump({"created": str(date.today()),
           "files": {p.replace("\\", "/"): {"bytes": os.path.getsize(p), "sha256": sha(p)} for p in sorted(set(files))}},
          open("docs/data_manifest.json", "w"), indent=2)
print(f"Saved docs/data_manifest.json ({len(set(files))} files hashed)")
print("Step 12 done.")
