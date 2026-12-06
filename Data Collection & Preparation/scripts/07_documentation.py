"""Step 7 - data dictionary, preprocessing report and a reproducibility check.

The reproducibility check runs step 6 again (fixed seeds) and compares the content hashes of the outputs.
Use --skip-repro to skip it.
"""
import ast
import glob
import hashlib
import os
import shutil
import subprocess
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import h5py
import pandas as pd

from src.utils import make_dirs, md_table, read_json

make_dirs("docs", "reports")
H5 = "data/processed/terraspectra_dataset.h5"
if not os.path.exists(H5):
    raise SystemExit("Final dataset not found. Run step 6 first.")


def csv_or_none(p):
    return pd.read_csv(p) if os.path.exists(p) else None


dsm = read_json("data/metadata/dataset_metadata.json")
quality = read_json("data/metadata/quality_report.json")
scene = read_json("data/metadata/scene_metadata.json")
smooth = read_json("data/metadata/smoothing_choice.json")
cw = read_json("data/processed/class_weights.json")
dist = csv_or_none("data/metadata/class_distribution_patches.csv")
fisher = csv_or_none("data/metadata/indices_fisher_scores.csv")
smooth_cmp = csv_or_none("data/metadata/smoothing_comparison.csv")
dataset_name = scene.get("dataset", "unknown")
is_test = "Indian" in dataset_name
classes = dsm.get("classes", {})
n_p = dsm.get("n_patches", {})
idx_names = dsm.get("indices", [])

# ---------------- data dictionary (generated from the real HDF5 file) ----------------
rows = []
with h5py.File(H5, "r") as f:
    f.visititems(lambda name, obj: rows.append({"path": name, "shape": str(obj.shape), "dtype": str(obj.dtype)})
                 if isinstance(obj, h5py.Dataset) else None)
    attrs = {k: (v.decode() if isinstance(v, bytes) else (v.tolist() if hasattr(v, "tolist") else v)) for k, v in f.attrs.items()}
meaning = {"X": "Hyperspectral patches (N, bands, P, P), per-band z-score using TRAIN statistics",
           "X_indices": "Vegetation-index patches (N, n_indices, P, P), z-score using TRAIN statistics",
           "y": "Patch label = majority class of the labelled pixels", "y_pixel": "Pixel labels inside each patch (-1 = unlabelled)",
           "valid_mask": "True where the pixel had valid image data (invalid pixels were set to 0 in X)",
           "coords_rc": "Top-left (row, col) of the patch in the scene grid", "purity": "Share of labelled pixels that belong to the patch label",
           "wavelengths_nm": "Wavelength (nm) of every band, same order as the X channels"}
dd = pd.DataFrame(rows)
dd["meaning"] = [meaning.get(p.split("/")[-1], "") for p in dd["path"]]
with open("docs/data_dictionary.md", "w", encoding="utf-8") as f:
    f.write(f"# Data dictionary ({date.today()})\n\nSource data: **{dataset_name}**"
            + (" (benchmark used to test the pipeline; replace with the real scene and disease labels)" if is_test else "") + "\n\n")
    f.write("## data/processed/terraspectra_dataset.h5\n\n" + md_table(dd) + "\n## Global attributes\n\n")
    f.write(md_table(pd.DataFrame({"key": list(attrs.keys()), "value": [str(v)[:120] for v in attrs.values()]})))
    f.write("\n## Label mapping\n\n" + md_table(pd.DataFrame({"label": list(classes.keys()), "class_name": list(classes.values())})))
    f.write("\n## Vegetation indices (channel order of X_indices)\n\n" + ", ".join(idx_names) + "\n")
    f.write("\n## Other files\n\n- normalization_train_stats.npz: per-band mean/std from the train split (apply to any new data)\n"
            "- split_indices.json: patch indices of train/val/test\n- class_weights.json: balanced class weights and train counts\n"
            "- train_oversampled_idx.npy: oversampled train index list (indices only)\n")
    f.write("\n## Preprocessing order\n\n1. Reflectance scaling 2. Water-band removal 3. Noisy-band removal 4. Cloud/shadow mask "
            "5. Gap filling 6. Reprojection (imagery bilinear, labels nearest) 7. Savitzky-Golay smoothing 8. Vegetation indices "
            "9. Label alignment 10. Non-overlapping patches 11. Spatial block split 12. Train-only z-score normalization\n")
print("Saved docs/data_dictionary.md")

# ---------------- preprocessing report ----------------
limits = []
if is_test:
    limits.append("The pipeline was validated on the Indian Pines benchmark (crop classes, NOT disease labels); wavelengths and georeference "
                  "are approximate/placeholder. Re-run the scripts on a real scene with real labels.")
limits += ["Cloud/shadow mask is a heuristic unless the official sensor mask is used (real EMIT crop uses the official mask).",
           "Weather risk thresholds (15-30 C, humidity > 80 %) are a generic proxy; disease-specific thresholds need a domain expert."]
if cw.get("rare_classes_lt5_train"):
    limits.append(f"Classes with fewer than 5 training patches: {cw['rare_classes_lt5_train']} (merge, drop or augment).")
figs = [("d9_alignment_check", "Label/image alignment"), ("d12_smoothing", "Savitzky-Golay smoothing"), ("d13_index_maps", "Vegetation index maps"),
        ("d17_spatial_split", "Spatial split"), ("d18_class_distribution_splits", "Class distribution per split")]
rep = f"""# Preprocessing report - TerraSpectra (data collection and preparation)
Date: {date.today()}

## 1. Objective
Build a clean, reproducible and leakage-free hyperspectral dataset (patches, labels, vegetation indices, weather features) for the modeling team.

## 2. Data used
- Dataset: {dataset_name}
- Scene shape (bands, H, W): {scene.get('shape_BHW')}
- Wavelength range: {scene.get('wavelength_min_nm')} - {scene.get('wavelength_max_nm')} nm

## 3. Cleaning and quality
| Item | Value |
|---|---|
""" + "".join(f"| {k} | {v} |\n" for k, v in quality.items()) + f"""
## 4. Reprojection
Imagery is resampled bilinearly and labels with nearest-neighbour, so class values are never interpolated.

## 5. Smoothing, normalization and indices
- Savitzky-Golay: window {smooth.get('savgol_window')}, polynomial order {smooth.get('savgol_polyorder')}
- Normalization: per-band z-score with TRAIN-patch statistics only
- Indices: {idx_names}

""" + ("### Smoothing comparison\n" + md_table(smooth_cmp.round(5)) + "\n" if smooth_cmp is not None else "") \
    + ("### Index separability\n" + md_table(fisher.round(4)) + "\n" if fisher is not None else "") + f"""
## 6. Dataset preparation
- Patch size {dsm.get('patch_size')}x{dsm.get('patch_size')}, non-overlapping
- Spatial block split (blocks of {dsm.get('block_size_patches')}x{dsm.get('block_size_patches')} patches, seed {dsm.get('split_seed')})
- Patches: train {n_p.get('train')}, val {n_p.get('val')}, test {n_p.get('test')}
- Classes: {len(classes)}; train imbalance ratio {cw.get('imbalance_ratio_train', 'NA')}
- Imbalance: balanced class weights (class_weights.json) and an oversampling index (train_oversampled_idx.npy)

""" + ("### Class distribution (patches)\n" + md_table(dist) + "\n" if dist is not None else "") + "## 7. Figures\n" \
    + "".join(f"- {t}: reports/figures/{n}.png\n" for n, t in figs if os.path.exists(f"reports/figures/{n}.png")) \
    + "\n## 8. Limitations\n" + "".join(f"- {x}\n" for x in limits) + """
## 9. Reproduction
```
pip install -r requirements.txt
python scripts/run_all.py
```
All randomness uses fixed seeds; reproducibility is checked in docs/reproducibility_check.md.
"""
open("reports/preprocessing_report.md", "w", encoding="utf-8").write(rep)
shutil.copy("reports/preprocessing_report.md", "docs/preprocessing_report.md")
print("Saved reports/preprocessing_report.md")

# ---------------- docstring check ----------------
missing = []
for p in sorted(glob.glob("src/*.py") + glob.glob("scripts/*.py")):
    tree = ast.parse(open(p, encoding="utf-8").read())
    if not ast.get_docstring(tree) and not p.endswith("__init__.py"):
        missing.append(f"{p}: no module docstring")
    missing += [f"{p}:{n.lineno} {n.name}() has no docstring" for n in ast.walk(tree) if p.startswith("src")
                and isinstance(n, ast.FunctionDef) and not ast.get_docstring(n) and not n.name.startswith("_")]
open("docs/code_quality.txt", "w").write("\n".join(missing) if missing else "All checked files have docstrings")
print(f"Docstring check: {len(missing)} item(s) -> docs/code_quality.txt")


# ---------------- reproducibility check ----------------
def content_hash():
    h = {}
    for p in ("data/processed/y.npy", "data/processed/coords.npy", "data/processed/split_indices.json",
              "data/processed/class_weights.json", "data/processed/train_oversampled_idx.npy"):
        if os.path.exists(p):
            h[p] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    with h5py.File(H5, "r") as f:
        for s in ("train", "val", "test"):
            h[f"h5:{s}/X"] = hashlib.sha256(f[s]["X"][:].tobytes()).hexdigest()[:16]
    return h


if "--skip-repro" not in sys.argv:
    before = content_hash()
    print("Re-running step 6 to verify reproducibility ...")
    r = subprocess.run([sys.executable, "scripts/06_build_final_dataset.py"], capture_output=True, text=True)
    after = content_hash()
    ok = r.returncode == 0 and before == after
    with open("docs/reproducibility_check.md", "w") as f:
        f.write(f"# Reproducibility check ({date.today()})\n\nStep 6 re-run with fixed seeds: **{'PASS' if ok else 'FAIL'}**\n\n"
                "| output | before | after | same |\n|---|---|---|---|\n")
        for k in before:
            f.write(f"| {k} | {before[k]} | {after.get(k)} | {before[k] == after.get(k)} |\n")
    print("Reproducibility:", "PASS" if ok else "FAIL (see docs/reproducibility_check.md)")
    if r.returncode != 0:
        print(r.stderr[-600:])
print("Step 7 done.")
