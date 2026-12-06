"""Step 8 - validate the dataset with simple baseline models (majority class, logistic regression, random forest).

This only checks that the dataset carries a learnable signal and shows why the spatial split matters.
It is NOT the project's final model.
"""
import json
import os
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from src.utils import make_dirs, read_json

SEED, N_BOOT, TOP_BANDS = 42, 300, 15
H5 = "data/processed/terraspectra_dataset.h5"
if not os.path.exists(H5):
    raise SystemExit("Final dataset not found. Run step 6 first.")
make_dirs("reports/figures", "data/metadata", "docs")
meta = read_json("data/metadata/dataset_metadata.json")
dataset_name = read_json("data/metadata/scene_metadata.json").get("dataset", "unknown")
is_test = "Indian" in dataset_name


def feats(g):
    """Patch features: mean spectrum (and mean indices) over the valid pixels of each patch."""
    X, vm, y = g["X"][:], g["valid_mask"][:], g["y"][:]
    w = vm[:, None].astype("float32")
    f = [(X * w).sum(axis=(2, 3)) / (w.sum(axis=(2, 3)) + 1e-8)]
    if "X_indices" in g:
        f.append((g["X_indices"][:] * w).sum(axis=(2, 3)) / (w.sum(axis=(2, 3)) + 1e-8))
    return np.concatenate(f, axis=1).astype("float32"), y


with h5py.File(H5, "r") as f:
    Xtr, ytr = feats(f["train"]); Xva, yva = feats(f["val"]); Xte, yte = feats(f["test"])
    wl = f["wavelengths_nm"][:]
    n_classes = int(f.attrs["n_classes"])
n_bands = len(wl)
print(f"Features: train {Xtr.shape}, val {Xva.shape}, test {Xte.shape} | classes {n_classes}")
if len(ytr) < 20 or len(np.unique(ytr)) < 2:
    raise SystemExit("Too few train patches/classes for a meaningful baseline.")

models = {"majority_class": DummyClassifier(strategy="most_frequent"),
          "logistic_regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
          "random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1)}
rows, preds = [], {}
for name, m in models.items():
    m.fit(Xtr, ytr)
    for split, X, y in (("val", Xva, yva), ("test", Xte, yte)):
        if len(y) == 0:
            continue
        p = m.predict(X)
        preds[(name, split)] = p
        rows.append({"model": name, "split": split, "n": len(y), "accuracy": round(accuracy_score(y, p), 4),
                     "balanced_acc": round(balanced_accuracy_score(y, p), 4),
                     "macro_f1": round(f1_score(y, p, average="macro", zero_division=0), 4)})
res = pd.DataFrame(rows)
res.to_csv("data/metadata/baseline_results.csv", index=False)
print(res.to_string(index=False))

ci = None
if len(yte) >= 10:
    p = preds[("random_forest", "test")]
    rng = np.random.default_rng(SEED)
    accs = [accuracy_score(yte[i], p[i]) for i in (rng.integers(0, len(yte), len(yte)) for _ in range(N_BOOT))]
    ci = (float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5)))
    print(f"RF test accuracy 95% bootstrap CI: {ci[0]:.3f} - {ci[1]:.3f} (n_test={len(yte)})")

# random split vs spatial split
Xall, yall = np.concatenate([Xtr, Xva, Xte]), np.concatenate([ytr, yva, yte])
strat = yall if np.bincount(yall).min() >= 2 else None
try:
    Xa, Xb, ya, yb = train_test_split(Xall, yall, test_size=0.3, random_state=SEED, stratify=strat)
except ValueError:
    Xa, Xb, ya, yb = train_test_split(Xall, yall, test_size=0.3, random_state=SEED)
rf_rand = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1).fit(Xa, ya)
rand_acc = accuracy_score(yb, rf_rand.predict(Xb))
rand_f1 = f1_score(yb, rf_rand.predict(Xb), average="macro", zero_division=0)
sp = res[(res["model"] == "random_forest") & (res["split"] == "test")]
spat_acc = float(sp["accuracy"].iloc[0]) if len(sp) else float("nan")
spat_f1 = float(sp["macro_f1"].iloc[0]) if len(sp) else float("nan")
gap = rand_acc - spat_acc
print(f"Random split accuracy {rand_acc:.3f} | spatial split accuracy {spat_acc:.3f} | gap {gap:+.3f}")
json.dump({"random_split": {"accuracy": rand_acc, "macro_f1": rand_f1}, "spatial_split": {"accuracy": spat_acc, "macro_f1": spat_f1}, "gap": gap},
          open("data/metadata/leakage_demo.json", "w"), indent=2)

fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["random split", "spatial split"], [rand_acc, spat_acc], color=["tab:red", "tab:green"])
ax.set_ylim(0, 1); ax.set_ylabel("accuracy (random forest)"); ax.set_title("Why the spatial split matters")
for i, v in enumerate([rand_acc, spat_acc]):
    ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
plt.tight_layout(); plt.savefig("reports/figures/d23_leakage_demo.png", dpi=150); plt.close()

# band importance and confusion matrix
rf = models["random_forest"]
imp = rf.feature_importances_
bimp = imp[:n_bands]
top = np.argsort(bimp)[::-1][:TOP_BANDS]
print(f"Top {TOP_BANDS} wavelengths (nm):", sorted(wl[top].round(0).astype(int).tolist()))
pd.DataFrame({"wavelength_nm": wl[top], "importance": bimp[top]}).to_csv("data/metadata/top_bands.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(wl, bimp); ax.scatter(wl[top], bimp[top], c="red", s=18, zorder=3)
ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("RF importance"); ax.set_title("Which spectral regions matter (red = top bands)")
plt.tight_layout(); plt.savefig("reports/figures/d23_band_importance.png", dpi=150); plt.close()
if len(yte):
    cm = confusion_matrix(yte, preds[("random_forest", "test")], labels=list(range(n_classes))).astype(float)
    cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    plt.colorbar(ax.imshow(cm, cmap="Blues", vmin=0, vmax=1), label="row-normalized")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Random forest: confusion matrix (test)")
    plt.tight_layout(); plt.savefig("reports/figures/d23_confusion_matrix.png", dpi=150); plt.close()

with open("docs/baseline_results.md", "w", encoding="utf-8") as f:
    f.write(f"# Baseline validation of the dataset ({date.today()})\n\nData: {dataset_name}\n\n")
    f.write("Purpose: confirm the dataset carries learnable signal and is leakage-free. NOT the project's final model.\n\n")
    f.write("| model | split | n | accuracy | balanced acc | macro-F1 |\n|---|---|---|---|---|---|\n")
    for r in res.itertuples():
        f.write(f"| {r.model} | {r.split} | {r.n} | {r.accuracy} | {r.balanced_acc} | {r.macro_f1} |\n")
    if ci:
        f.write(f"\nRF test accuracy 95% bootstrap CI: {ci[0]:.3f} - {ci[1]:.3f}\n")
    f.write(f"\nRandom split accuracy {rand_acc:.3f} vs spatial split {spat_acc:.3f} (gap {gap:+.3f}).\n")
    f.write(f"\nTop wavelengths (nm): {sorted(wl[top].round(0).astype(int).tolist())}\n")
    if is_test:
        f.write("\nNote: computed on the Indian Pines benchmark (crop classes, not disease) to test the pipeline.\n")
print("Step 8 done.")
