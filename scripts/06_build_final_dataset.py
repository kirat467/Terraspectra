"""Step 6 - patches, spatial train/val/test split, class imbalance handling and the final HDF5 dataset.

Key rules:
  * patches do not overlap, and the split is done by spatial blocks (no random pixel split -> no leakage)
  * normalization statistics come from the TRAIN patches only
Output: data/processed/terraspectra_dataset.h5 (+ class weights, split indices, oversampling index, dataset card)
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
import yaml

from src.utils import make_dirs, read_json

# ===================== SETTINGS =====================
PATCH_SIZE = None            # None = automatic (32 / 16 / 8 depending on the image size)
MIN_LABELED_FRACTION = 0.25  # a patch needs at least this fraction of labelled pixels
MIN_PURITY = 0.0             # 0 keeps all patches; e.g. 0.6 keeps only patches dominated by one class
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
N_SPLIT_TRIES = 300
MAX_OVERSAMPLE_FACTOR = 5
# ====================================================

make_dirs("data/processed", "reports/figures", "data/metadata", "docs")
cfg = yaml.safe_load(open("config/config.yaml"))
MAX_NAN_FRACTION = cfg["dataset"]["max_nan_fraction"]

need = ["data/interim/smoothed_reflectance.npy", "data/interim/labels_aligned.npy", "data/interim/wavelengths_clean.npy"]
for p in need:
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found. Run steps 03-05 first.")
refl = np.load(need[0]).astype("float32")
labels = np.load(need[1]).astype("int32")
wl = np.load(need[2])
B, H, W = refl.shape
assert labels.shape == (H, W), "label / image shape mismatch"

if os.path.exists("data/interim/indices_cube.npy"):
    idx_cube = np.load("data/interim/indices_cube.npy").astype("float32")
    idx_names = read_json("data/metadata/indices_names.json", [])
else:
    idx_cube, idx_names = np.zeros((0, H, W), "float32"), []
K = idx_cube.shape[0]

class_names = {}
if os.path.exists("data/metadata/label_stats.csv"):
    ls = pd.read_csv("data/metadata/label_stats.csv")
    class_names = {int(r.new_label): str(r.class_name) for r in ls.itertuples()}

n_classes = int(labels.max()) + 1 if labels.max() >= 0 else 0
if n_classes == 0:
    raise SystemExit("No labels found (all -1). Add data/labels/field_points.csv (see README) and re-run step 5.")
nan_px = np.isnan(refl).any(axis=0)

# sparse point labels (field points) need a small patch and a low labelled-fraction threshold
labelled_share = float((labels >= 0).sum()) / max(int((~nan_px).sum()), 1)
sparse = labelled_share < 0.05
if PATCH_SIZE is None:
    m = min(H, W)
    PATCH_SIZE = 8 if sparse else (32 if m >= 256 else (16 if m >= 96 else 8))
if sparse:
    MIN_LABELED_FRACTION = 0.005
P = PATCH_SIZE
print(f"Reflectance {refl.shape} | indices {idx_cube.shape} | classes {n_classes} | labelled share {labelled_share:.3%}"
      f"{' (sparse point labels)' if sparse else ''}\nPatch size {P}, stride {P} (non-overlapping)")

# ---------------- patch extraction ----------------
coords, y, purity = [], [], []
skipped = {"nan": 0, "unlabelled": 0, "impure": 0}
for i in range(0, H - P + 1, P):
    for j in range(0, W - P + 1, P):
        if nan_px[i:i + P, j:j + P].mean() > MAX_NAN_FRACTION:
            skipped["nan"] += 1
            continue
        lab = labels[i:i + P, j:j + P]
        lm = lab >= 0
        if lm.mean() < MIN_LABELED_FRACTION:
            skipped["unlabelled"] += 1
            continue
        cnt = np.bincount(lab[lm], minlength=n_classes)
        maj = int(cnt.argmax())
        pur = cnt[maj] / lm.sum()
        if pur < MIN_PURITY:
            skipped["impure"] += 1
            continue
        coords.append((i, j)); y.append(maj); purity.append(pur)
coords, y, purity = np.array(coords, dtype="int32"), np.array(y, dtype="int32"), np.array(purity, dtype="float32")
N = len(y)
print(f"Patches kept: {N} | skipped: {skipped} | mean purity {purity.mean() if N else 0:.2f}")
if N < 20:
    raise SystemExit("Fewer than 20 patches. Add more labels or lower the thresholds above.")


def cut(arr, c):
    return np.stack([arr[:, i:i + P, j:j + P] for i, j in c]).astype("float32")


X_raw = cut(refl, coords)
X_idx_raw = cut(idx_cube, coords) if K else np.zeros((N, 0, P, P), "float32")
Y_map = np.stack([labels[i:i + P, j:j + P] for i, j in coords]).astype("int16")
valid_mask = ~np.isnan(X_raw).any(axis=1)

gi = [int(np.argmin(np.abs(wl - w))) for w in (800, 650, 550)]
sel = np.random.default_rng(SEED).choice(N, size=min(10, N), replace=False)
fig, ax = plt.subplots(2, 5, figsize=(14, 6))
for a in ax.ravel():
    a.axis("off")
for a, k in zip(ax.ravel(), sel):
    rgb = np.nan_to_num(X_raw[k][gi]).transpose(1, 2, 0)
    lo, hi = np.percentile(rgb, (2, 98))
    a.imshow(np.clip((rgb - lo) / (hi - lo + 1e-9), 0, 1))
    a.set_title(f"y={y[k]} {class_names.get(int(y[k]), '')[:14]}", fontsize=8)
plt.tight_layout(); plt.savefig("reports/figures/d16_sample_patches.png", dpi=140); plt.close()

# ---------------- spatial block split ----------------
BS = max(2, min(8, int(min(H, W) / P / 4)))
block_key = [(int(r) // (P * BS), int(c) // (P * BS)) for r, c in coords]
uniq_blocks = sorted(set(block_key))
blocks_arr = np.array([uniq_blocks.index(b) for b in block_key])
nb = len(uniq_blocks)
present = np.where(np.bincount(y, minlength=n_classes) >= 3)[0]
targets = np.array([RATIOS["train"], RATIOS["val"], RATIOS["test"]])
names3 = ["train", "val", "test"]
print(f"Block size {BS}x{BS} patches | blocks with data: {nb}")


def assign(seed):
    order = np.random.default_rng(seed).permutation(nb)
    per_block = np.bincount(blocks_arr, minlength=nb)
    got, bs = np.zeros(3), np.zeros(nb, dtype=int)
    for b in order:
        s = int(np.argmax(targets * per_block.sum() - got))
        bs[b] = s
        got[s] += per_block[b]
    return bs


def score(bs):
    sp = bs[blocks_arr]
    frac = np.array([(sp == s).mean() for s in range(3)])
    miss = [int((np.bincount(y[sp == s], minlength=n_classes)[present] == 0).sum()) for s in range(3)]
    return 100 * miss[0] + 10 * (miss[1] + miss[2]) + 5 * np.abs(frac - targets).sum(), miss, frac


best = None
for t in range(N_SPLIT_TRIES):                 # only looks at label coverage, never at model results
    bs_ = assign(SEED + t)
    sc, miss, frac = score(bs_)
    if best is None or sc < best[0]:
        best = (sc, bs_, miss, frac, SEED + t)
_, best_blocks, miss, frac, used_seed = best
split_arr = best_blocks[blocks_arr]
idx = {n: np.where(split_arr == s)[0] for s, n in enumerate(names3)}
print(f"Split seed {used_seed} | fractions train/val/test {np.round(frac, 3).tolist()} | classes missing (train,val,test) {miss}")
if miss[0] > 0:
    print("WARNING: some classes have no train patches (consider merging rare classes).")

owner = np.zeros((H, W), dtype="int16")
for (i, j) in coords:
    owner[i:i + P, j:j + P] += 1
assert owner.max() <= 1, "patches overlap in pixels"
for a_, b_ in (("train", "val"), ("train", "test"), ("val", "test")):
    assert not (set(idx[a_]) & set(idx[b_])), f"{a_}/{b_} share patches"

smap = np.zeros((H, W), dtype="int8")
for k, (i, j) in enumerate(coords):
    smap[i:i + P, j:j + P] = split_arr[k] + 1
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].imshow(np.ma.masked_equal(labels, -1), cmap="nipy_spectral"); ax[0].set_title("Labels")
ax[1].imshow(smap, cmap=matplotlib.colors.ListedColormap(["white", "tab:blue", "tab:orange", "tab:green"]), vmin=0, vmax=3)
ax[1].set_title("Spatial split: blue=train orange=val green=test")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig("reports/figures/d17_spatial_split.png", dpi=150); plt.close()
json.dump({"seed": used_seed, "block_size_patches": BS, "patch_size": P, **{k: v.tolist() for k, v in idx.items()}},
          open("data/processed/split_indices.json", "w"))

# ---------------- normalization (train statistics only) ----------------
tr = idx["train"]
if len(tr) == 0:
    raise SystemExit("Empty train split. Adjust the settings and re-run.")


def train_stats(Xr):
    if Xr.shape[1] == 0:
        return np.zeros(0, "float32"), np.ones(0, "float32")
    t = Xr[tr].transpose(1, 0, 2, 3).reshape(Xr.shape[1], -1)
    return np.nanmean(t, axis=1).astype("float32"), (np.nanstd(t, axis=1) + 1e-8).astype("float32")


def norm(Xr, m, s):
    return Xr if Xr.shape[1] == 0 else ((Xr - m[None, :, None, None]) / s[None, :, None, None]).astype("float32")


mu, sd = train_stats(X_raw)
mu_i, sd_i = train_stats(X_idx_raw)
X = np.where(~valid_mask[:, None, :, :], 0.0, norm(X_raw, mu, sd)).astype("float32")
X_idx = np.where(np.isnan(norm(X_idx_raw, mu_i, sd_i)), 0.0, norm(X_idx_raw, mu_i, sd_i)).astype("float32") if K else X_idx_raw
np.savez("data/processed/normalization_train_stats.npz", mean=mu, std=sd, idx_mean=mu_i, idx_std=sd_i, wavelengths=wl)

# ---------------- class imbalance ----------------
rows = []
for n_ in names3:
    cs = np.bincount(y[idx[n_]], minlength=n_classes)
    rows += [{"split": n_, "class": c, "patches": int(cs[c])} for c in range(n_classes)]
pivot = pd.DataFrame(rows).pivot(index="class", columns="split", values="patches")[names3]
pivot.insert(0, "name", [class_names.get(c, f"class_{c}") for c in pivot.index])
pivot["total"] = pivot[names3].sum(axis=1)
pivot.to_csv("data/metadata/class_distribution_patches.csv")
print(pivot.to_string())

ctr = np.bincount(y[tr], minlength=n_classes).astype(float)
present_tr = ctr > 0
cw = np.zeros(n_classes)
cw[present_tr] = len(tr) / (present_tr.sum() * ctr[present_tr])
ratio = float(ctr[present_tr].max() / ctr[present_tr].min())
print(f"Train imbalance ratio (max/min): {ratio:.1f}x")

rng = np.random.default_rng(SEED)
target = max(int(np.median(ctr[present_tr])), 1)
over_idx = list(tr)
for c in np.where(present_tr)[0]:
    have = int(ctr[c])
    if have < target:
        extra = min(target - have, have * (MAX_OVERSAMPLE_FACTOR - 1))
        over_idx += rng.choice(tr[y[tr] == c], size=extra, replace=True).tolist()
np.save("data/processed/train_oversampled_idx.npy", np.array(over_idx, dtype="int64"))
rare = [int(c) for c in np.where(present_tr & (ctr < 5))[0]]
json.dump({"class_weights_balanced": {int(c): float(cw[c]) for c in range(n_classes)},
           "train_patch_counts": {int(c): int(ctr[c]) for c in range(n_classes)},
           "imbalance_ratio_train": ratio, "rare_classes_lt5_train": rare},
          open("data/processed/class_weights.json", "w"), indent=2)

fig, ax = plt.subplots(figsize=(11, 4.5))
xs = np.arange(n_classes)
for k, n_ in enumerate(names3):
    ax.bar(xs + (k - 1) * 0.27, pivot[n_].values, 0.27, label=n_)
ax.set_xlabel("class"); ax.set_ylabel("patches"); ax.set_title("Patch count per class per split"); ax.legend()
plt.tight_layout(); plt.savefig("reports/figures/d18_class_distribution_splits.png", dpi=150); plt.close()

# ---------------- save + validate ----------------
out = "data/processed/terraspectra_dataset.h5"
with h5py.File(out, "w") as f:
    for n_ in names3:
        g, ii = f.create_group(n_), idx[n_]
        g.create_dataset("X", data=X[ii], compression="gzip", compression_opts=4)
        if K:
            g.create_dataset("X_indices", data=X_idx[ii], compression="gzip", compression_opts=4)
        g.create_dataset("y", data=y[ii])
        g.create_dataset("y_pixel", data=Y_map[ii], compression="gzip")
        g.create_dataset("valid_mask", data=valid_mask[ii])
        g.create_dataset("coords_rc", data=coords[ii])
        g.create_dataset("purity", data=purity[ii])
    f.create_dataset("wavelengths_nm", data=wl)
    f.attrs.update({"patch_size": P, "n_bands": B, "n_indices": K, "indices": json.dumps(idx_names), "n_classes": n_classes,
                    "split_seed": used_seed, "created": str(date.today()),
                    "normalization": "per-band z-score using TRAIN patch statistics only",
                    "label_unlabelled_value": -1, "layout": "X: (N, bands, P, P)"})
np.save("data/processed/y.npy", y)
np.save("data/processed/coords.npy", coords)
json.dump({"patch_size": P, "bands": B, "wavelengths_nm": wl.tolist(), "indices": idx_names,
           "classes": {int(c): class_names.get(c, f"class_{c}") for c in range(n_classes)},
           "n_patches": {k: int(len(v)) for k, v in idx.items()}, "split_seed": used_seed, "block_size_patches": BS},
          open("data/metadata/dataset_metadata.json", "w"), indent=2)

with h5py.File(out, "r") as f:
    for n_ in names3:
        Xs, ys = f[n_]["X"], f[n_]["y"][:]
        assert Xs.shape[0] == len(ys) == len(idx[n_]), f"{n_}: size mismatch"
        assert not np.isnan(Xs[:]).any() and not np.isinf(Xs[:]).any(), f"{n_}: NaN/inf in X"
        if len(ys):
            assert ys.min() >= 0 and ys.max() < n_classes, f"{n_}: label out of range"
        print(f"OK {n_:5s} X{Xs.shape} classes={sorted(set(ys.tolist()))}")

with open("docs/dataset_card.md", "w", encoding="utf-8") as f:
    f.write(f"# Dataset card ({date.today()})\n\n- File: data/processed/terraspectra_dataset.h5 (groups: train / val / test)\n")
    f.write(f"- X: (N, {B}, {P}, {P}) float32, per-band z-score with train statistics\n- X_indices: (N, {K}, {P}, {P}) {idx_names}\n")
    f.write("- y: patch label (majority class); y_pixel: pixel labels (-1 = unlabelled); valid_mask: usable pixels\n")
    f.write(f"- Patches: {N} -> train {len(idx['train'])}, val {len(idx['val'])}, test {len(idx['test'])}\n")
    f.write(f"- Classes: {n_classes}; train imbalance ratio {ratio:.1f}x; class weights in class_weights.json\n")
    f.write(f"- Split: spatial blocks of {BS}x{BS} patches, seed {used_seed}; no pixel is shared between splits\n")
    f.write("- Normalization statistics: normalization_train_stats.npz; oversampling index: train_oversampled_idx.npy\n")
print("Step 6 done. Dataset:", out)
