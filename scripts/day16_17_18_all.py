"""
TerraSpectra Data Preparation
Day 16: Patch Extraction
Day 17: Spatial Train/Validation/Test Split
Day 18: Normalization, Class Balancing and HDF5 Export

Developer: Kailash Kumar
Project: TerraSpectra - Hyperspectral Crop Disease Forecasting
"""

import os
import sys
import json
import subprocess
from datetime import date

# ============================================================
# PROJECT SETUP
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

os.chdir(PROJECT_ROOT)

print("=" * 65)
print("TERRASPECTRA - DAY 16, 17 AND 18")
print("=" * 65)
print("Working directory:", os.getcwd())


# ============================================================
# SETTINGS
# ============================================================

PATCH_SIZE = None

MAX_NAN_FRACTION = 0.20
MIN_LABELED_FRACTION = 0.25
MIN_PURITY = 0.0

RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}

SEED = 42
N_SPLIT_TRIES = 300
MAX_OVERSAMPLE_FACTOR = 5


# ============================================================
# IMPORT LIBRARIES
# ============================================================

import numpy as np
import pandas as pd
import h5py

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

for folder in [
    "data/processed",
    "reports/figures",
    "data/metadata",
    "docs"
]:
    os.makedirs(folder, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def mark(days, hours="3"):

    if os.path.exists("scripts/mark_done.py"):

        for day in days:

            subprocess.run(
                [
                    sys.executable,
                    "scripts/mark_done.py",
                    str(day),
                    hours
                ],
                stdout=subprocess.DEVNULL
            )


def git_commit(message):

    try:

        subprocess.run(
            ["git", "add", "-A"],
            check=True
        )

        result = subprocess.run(
            ["git", "commit", "-m", message],
            check=False
        )

        if result.returncode == 0:

            print("Git commit successful.")

        else:

            print("No new changes or commit skipped.")

        remote = subprocess.run(
            ["git", "remote"],
            capture_output=True,
            text=True
        )

        if remote.stdout.strip():

            subprocess.run(
                ["git", "push"],
                check=False
            )

            print("GitHub push completed.")

        else:

            print("Git remote not configured.")

    except Exception as error:

        print("Git error:", error)


# ============================================================
# LOAD PREVIOUS DAY OUTPUTS
# ============================================================

print("\nLoading previous project outputs...")

required_files = [

    "data/interim/smoothed_reflectance.npy",

    "data/interim/labels_aligned.npy",

    "data/interim/wavelengths_clean.npy"

]

for file_path in required_files:

    if not os.path.exists(file_path):

        raise SystemExit(
            f"Required file missing: {file_path}\n"
            "Run previous day scripts first."
        )


# Load hyperspectral reflectance

refl = np.load(
    required_files[0]
).astype("float32")


# Load aligned labels

labels = np.load(
    required_files[1]
).astype("int32")


# Load wavelengths

wl = np.load(
    required_files[2]
)


B, H, W = refl.shape


# ============================================================
# LOAD VEGETATION INDICES
# ============================================================

indices_path = "data/interim/indices_cube.npy"

if os.path.exists(indices_path):

    idx_cube = np.load(
        indices_path
    ).astype("float32")

    with open(
        "data/metadata/indices_names.json",
        encoding="utf-8"
    ) as f:

        idx_names = json.load(f)

else:

    idx_cube = np.zeros(
        (0, H, W),
        dtype="float32"
    )

    idx_names = []


K = idx_cube.shape[0]


# ============================================================
# LOAD CLASS NAMES
# ============================================================

class_names = {}

stats_path = "data/metadata/label_stats.csv"

if os.path.exists(stats_path):

    stats = pd.read_csv(stats_path)

    class_names = {

        int(row.new_label): str(row.class_name)

        for row in stats.itertuples()

    }


print("Reflectance shape:", refl.shape)

print("Indices shape:", idx_cube.shape)

print("Labels shape:", labels.shape)


# ============================================================
# VALIDATE INPUT DATA
# ============================================================

if labels.shape != (H, W):

    raise ValueError(
        "Image and label dimensions do not match."
    )


n_classes_total = (
    int(labels.max()) + 1
    if labels.max() >= 0
    else 0
)


if n_classes_total == 0:

    raise SystemExit(
        "No labelled pixels found. Check Day 15 labels."
    )


if idx_cube.shape[1:] != (H, W):

    raise ValueError(
        "Vegetation index dimensions do not match image."
    )


# ============================================================
# AUTOMATIC PATCH SIZE
# ============================================================

if PATCH_SIZE is None:

    minimum_dimension = min(H, W)

    if minimum_dimension >= 256:

        PATCH_SIZE = 32

    elif minimum_dimension >= 96:

        PATCH_SIZE = 16

    else:

        PATCH_SIZE = 8


P = PATCH_SIZE

STRIDE = P

print("\nSelected patch size:", P)


nan_pixels = np.isnan(refl).any(axis=0)


# ============================================================
# DAY 16: PATCH EXTRACTION
# ============================================================

print("\n" + "=" * 65)

print("DAY 16: HYPERSPECTRAL PATCH EXTRACTION")

print("=" * 65)


coords = []

patch_labels = []

purity = []

label_fraction = []


skipped = {

    "nan": 0,

    "unlabelled": 0,

    "impure": 0

}


# Extract image patches

for i in range(
    0,
    H - P + 1,
    STRIDE
):

    for j in range(
        0,
        W - P + 1,
        STRIDE
    ):

        # Invalid pixel check

        patch_nan = nan_pixels[
            i:i + P,
            j:j + P
        ]

        if patch_nan.mean() > MAX_NAN_FRACTION:

            skipped["nan"] += 1

            continue


        # Extract labels

        lab = labels[
            i:i + P,
            j:j + P
        ]

        valid_labels = lab >= 0

        if valid_labels.mean() < MIN_LABELED_FRACTION:

            skipped["unlabelled"] += 1

            continue


        # Majority class

        counts = np.bincount(
            lab[valid_labels],
            minlength=n_classes_total
        )

        majority_class = int(
            counts.argmax()
        )

        patch_purity = (
            counts[majority_class]
            / valid_labels.sum()
        )


        if patch_purity < MIN_PURITY:

            skipped["impure"] += 1

            continue


        coords.append((i, j))

        patch_labels.append(
            majority_class
        )

        purity.append(
            patch_purity
        )

        label_fraction.append(
            valid_labels.mean()
        )


coords = np.asarray(
    coords,
    dtype="int32"
)

y = np.asarray(
    patch_labels,
    dtype="int32"
)

purity = np.asarray(
    purity,
    dtype="float32"
)


N = len(y)


print("Total patches:", N)

print("Skipped patches:", skipped)


if N < 3:

    raise SystemExit(
        "Too few valid patches. Check labels or reduce patch size."
    )


print(
    "Average patch purity:",
    round(float(purity.mean()), 3)
)


# ============================================================
# PATCH EXTRACTION FUNCTION
# ============================================================

def extract_patches(array, coordinates):

    return np.stack([

        array[
            :,
            i:i + P,
            j:j + P
        ]

        for i, j in coordinates

    ]).astype("float32")


# Reflectance patches

X_raw = extract_patches(
    refl,
    coords
)


# Vegetation index patches

if K:

    X_idx_raw = extract_patches(
        idx_cube,
        coords
    )

else:

    X_idx_raw = np.zeros(
        (N, 0, P, P),
        dtype="float32"
    )


# Pixel-wise labels

Y_map = np.stack([

    labels[
        i:i + P,
        j:j + P
    ]

    for i, j in coords

]).astype("int16")


# Valid pixel mask

valid_mask = ~np.isnan(
    X_raw
).any(axis=1)


print("Reflectance patches:", X_raw.shape)

print("Index patches:", X_idx_raw.shape)

print("Label patches:", Y_map.shape)


# ============================================================
# SAVE PATCH VISUALIZATION
# ============================================================

if len(wl) == B:

    band_indices = [

        int(np.argmin(np.abs(wl - value)))

        for value in (800, 650, 550)

    ]

    selected = np.random.default_rng(
        SEED
    ).choice(
        N,
        size=min(10, N),
        replace=False
    )

    fig, axes = plt.subplots(
        2,
        5,
        figsize=(14, 6)
    )

    for ax in axes.ravel():

        ax.axis("off")


    for ax, k in zip(
        axes.ravel(),
        selected
    ):

        rgb = np.nan_to_num(
            X_raw[k][band_indices]
        ).transpose(1, 2, 0)

        low, high = np.percentile(
            rgb,
            (2, 98)
        )

        rgb = np.clip(
            (rgb - low) / (high - low + 1e-9),
            0,
            1
        )

        ax.imshow(rgb)

        ax.set_title(
            f"Class={y[k]} | Purity={purity[k]:.2f}"
        )


    plt.tight_layout()

    plt.savefig(
        "reports/figures/d16_sample_patches.png",
        dpi=140
    )

    plt.close()


mark([16])


# ============================================================
# DAY 17: SPATIAL TRAIN VALIDATION TEST SPLIT
# ============================================================

print("\n" + "=" * 65)

print("DAY 17: SPATIAL DATASET SPLITTING")

print("=" * 65)


BLOCK_SIZE = max(
    2,
    min(
        8,
        int(min(H, W) / P / 4)
    )
)


block_pixels = P * BLOCK_SIZE


block_keys = [

    (
        int(row) // block_pixels,
        int(col) // block_pixels
    )

    for row, col in coords

]


unique_blocks = sorted(
    set(block_keys)
)


block_ids = np.array([

    unique_blocks.index(block)

    for block in block_keys

])


number_of_blocks = len(
    unique_blocks
)


print("Spatial blocks:", number_of_blocks)


# Split configuration

split_names = [
    "train",
    "val",
    "test"
]


target_ratios = np.array([

    RATIOS["train"],
    RATIOS["val"],
    RATIOS["test"]

])


class_total = np.bincount(
    y,
    minlength=n_classes_total
)


present_classes = np.where(
    class_total >= 3
)[0]


# ============================================================
# BLOCK ASSIGNMENT
# ============================================================

def assign_blocks(seed):

    rng = np.random.default_rng(seed)

    order = rng.permutation(
        number_of_blocks
    )

    counts = np.bincount(
        block_ids,
        minlength=number_of_blocks
    )

    assigned = np.zeros(
        number_of_blocks,
        dtype=int
    )

    obtained = np.zeros(3)


    for block in order:

        deficit = (
            target_ratios * counts.sum()
            - obtained
        )

        split = int(
            np.argmax(deficit)
        )

        assigned[block] = split

        obtained[split] += counts[block]


    return assigned


# ============================================================
# SPLIT QUALITY SCORE
# ============================================================

def calculate_score(block_assignment):

    split_assignment = block_assignment[
        block_ids
    ]

    fractions = np.array([

        (split_assignment == s).mean()

        for s in range(3)

    ])


    missing = []

    for s in range(3):

        counts = np.bincount(
            y[split_assignment == s],
            minlength=n_classes_total
        )

        missing.append(
            int(
                (counts[present_classes] == 0).sum()
            )
        )


    score = (

        100 * missing[0]

        + 10 * (
            missing[1] + missing[2]
        )

        + 5 * np.abs(
            fractions - target_ratios
        ).sum()

    )

    return score, missing, fractions


# ============================================================
# FIND BEST SPATIAL SPLIT
# ============================================================

best = None


for attempt in range(N_SPLIT_TRIES):

    assignment = assign_blocks(
        SEED + attempt
    )

    score, missing, fractions = calculate_score(
        assignment
    )

    if best is None or score < best[0]:

        best = (
            score,
            assignment,
            missing,
            fractions,
            SEED + attempt
        )


_, best_blocks, missing, fractions, used_seed = best


split_assignment = best_blocks[
    block_ids
]


split_indices = {

    name: np.where(
        split_assignment == index
    )[0]

    for index, name in enumerate(split_names)

}


print("Best seed:", used_seed)

print(
    "Train / Val / Test:",
    np.round(fractions, 3)
)

print(
    "Missing classes:",
    missing
)


if missing[0] > 0:

    print(
        "WARNING: Some classes are missing from training."
    )


# ============================================================
# LEAKAGE VALIDATION
# ============================================================

owner = np.zeros(
    (H, W),
    dtype="int16"
)


for i, j in coords:

    owner[
        i:i + P,
        j:j + P
    ] += 1


assert owner.max() <= 1, (
    "Overlapping patches detected!"
)


for first, second in [

    ("train", "val"),

    ("train", "test"),

    ("val", "test")

]:

    assert not (
        set(split_indices[first])
        & set(split_indices[second])
    )


print("Spatial leakage check: PASSED")


# ============================================================
# SAVE SPATIAL SPLIT FIGURE
# ============================================================

split_map = np.zeros(
    (H, W),
    dtype="int8"
)


for k, (i, j) in enumerate(coords):

    split_map[
        i:i + P,
        j:j + P
    ] = split_assignment[k] + 1


cmap = matplotlib.colors.ListedColormap([

    "white",
    "tab:blue",
    "tab:orange",
    "tab:green"

])


fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5)
)


axes[0].imshow(
    np.ma.masked_equal(labels, -1),
    cmap="nipy_spectral"
)

axes[0].set_title(
    "Ground Truth Labels"
)


axes[1].imshow(
    split_map,
    cmap=cmap,
    vmin=0,
    vmax=3
)

axes[1].set_title(
    "Spatial Train / Val / Test Split"
)


for ax in axes:

    ax.axis("off")


plt.tight_layout()

plt.savefig(
    "reports/figures/d17_spatial_split.png",
    dpi=150
)

plt.close()


json.dump(

    {
        "seed": int(used_seed),

        "block_size_patches": int(BLOCK_SIZE),

        "patch_size": int(P),

        **{
            key: value.tolist()
            for key, value in split_indices.items()
        }

    },

    open(
        "data/processed/split_indices.json",
        "w"
    ),

    indent=2

)


mark([17])


# ============================================================
# DAY 18: TRAIN-ONLY NORMALIZATION
# ============================================================

print("\n" + "=" * 65)

print("DAY 18: NORMALIZATION AND CLASS BALANCING")

print("=" * 65)


train_idx = split_indices["train"]


if len(train_idx) == 0:

    raise SystemExit(
        "Training split is empty."
    )


# ============================================================
# NORMALIZATION STATISTICS
# ============================================================

def calculate_train_stats(data):

    if data.shape[1] == 0:

        return (

            np.zeros(0, dtype="float32"),

            np.ones(0, dtype="float32")

        )


    train_data = data[
        train_idx
    ].transpose(
        1,
        0,
        2,
        3
    ).reshape(
        data.shape[1],
        -1
    )


    mean = np.nanmean(
        train_data,
        axis=1
    )


    std = np.nanstd(
        train_data,
        axis=1
    ) + 1e-8


    return (

        mean.astype("float32"),

        std.astype("float32")

    )


mean, std = calculate_train_stats(
    X_raw
)


idx_mean, idx_std = calculate_train_stats(
    X_idx_raw
)


# ============================================================
# APPLY Z-SCORE NORMALIZATION
# ============================================================

def normalize(data, mean, std):

    if data.shape[1] == 0:

        return data


    normalized = (

        data - mean[
            None, :, None, None
        ]

    ) / std[
        None, :, None, None
    ]


    return normalized.astype(
        "float32"
    )


X = normalize(
    X_raw,
    mean,
    std
)


X_indices = normalize(
    X_idx_raw,
    idx_mean,
    idx_std
)


# Invalid pixels are set to zero.
# valid_mask preserves the original validity information.

invalid = ~valid_mask[:, None, :, :]

X = np.where(
    invalid,
    0.0,
    X
).astype("float32")


if K:

    X_indices = np.nan_to_num(
        X_indices,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    ).astype("float32")


# Save normalization parameters

np.savez(

    "data/processed/normalization_train_stats.npz",

    mean=mean,

    std=std,

    idx_mean=idx_mean,

    idx_std=idx_std,

    wavelengths=wl

)


print(
    "Normalization calculated using training data only."
)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\nCalculating class distribution...")


distribution = []


for split in split_names:

    split_y = y[
        split_indices[split]
    ]


    counts = np.bincount(
        split_y,
        minlength=n_classes_total
    )


    for class_id in range(
        n_classes_total
    ):

        distribution.append({

            "split": split,

            "class": class_id,

            "class_name": class_names.get(
                class_id,
                f"class_{class_id}"
            ),

            "patches": int(
                counts[class_id]
            )

        })


dist = pd.DataFrame(
    distribution
)


pivot = dist.pivot(
    index="class",
    columns="split",
    values="patches"
).reindex(
    columns=split_names,
    fill_value=0
)


pivot.insert(
    0,
    "class_name",
    [
        class_names.get(c, f"class_{c}")
        for c in pivot.index
    ]
)


pivot["total"] = pivot[
    split_names
].sum(axis=1)


pivot.to_csv(
    "data/metadata/class_distribution_patches.csv"
)


print(pivot.to_string())


# ============================================================
# BALANCED CLASS WEIGHTS
# ============================================================

train_counts = np.bincount(
    y[train_idx],
    minlength=n_classes_total
).astype(float)


present_train = train_counts > 0


class_weights = np.zeros(
    n_classes_total
)


class_weights[present_train] = (

    len(train_idx)

    / (

        present_train.sum()

        * train_counts[present_train]

    )

)


imbalance_ratio = (

    train_counts[present_train].max()

    / train_counts[present_train].min()

)


print(
    "Training imbalance ratio:",
    round(float(imbalance_ratio), 2)
)


# ============================================================
# OVERSAMPLING INDEX
# ============================================================

rng = np.random.default_rng(
    SEED
)


target_count = max(

    int(
        np.median(
            train_counts[present_train]
        )
    ),

    1

)


oversampled = list(
    train_idx
)


for class_id in np.where(
    present_train
)[0]:

    current_count = int(
        train_counts[class_id]
    )


    if current_count < target_count:

        extra = min(

            target_count - current_count,

            current_count * (
                MAX_OVERSAMPLE_FACTOR - 1
            )

        )


        class_pool = train_idx[
            y[train_idx] == class_id
        ]


        oversampled.extend(

            rng.choice(

                class_pool,

                size=extra,

                replace=True

            ).tolist()

        )


oversampled = np.asarray(
    oversampled,
    dtype="int64"
)


np.save(
    "data/processed/train_oversampled_idx.npy",
    oversampled
)


print(
    "Oversampled training indices:",
    len(oversampled)
)


# ============================================================
# SAVE CLASS WEIGHTS
# ============================================================

rare_classes = [

    int(c)

    for c in np.where(
        present_train & (train_counts < 5)
    )[0]

]


weights_data = {

    "class_weights_balanced": {

        int(c): float(class_weights[c])

        for c in range(n_classes_total)

    },

    "train_patch_counts": {

        int(c): int(train_counts[c])

        for c in range(n_classes_total)

    },

    "imbalance_ratio_train": float(
        imbalance_ratio
    ),

    "rare_classes_lt5_train": rare_classes

}


with open(
    "data/processed/class_weights.json",
    "w"
) as f:

    json.dump(
        weights_data,
        f,
        indent=2
    )


# ============================================================
# CLASS DISTRIBUTION VISUALIZATION
# ============================================================

fig, ax = plt.subplots(
    figsize=(11, 5)
)


x = np.arange(
    n_classes_total
)


width = 0.27


for i, split in enumerate(
    split_names
):

    ax.bar(

        x + (i - 1) * width,

        pivot[split].values,

        width,

        label=split

    )


ax.set_xlabel("Class")

ax.set_ylabel("Number of patches")

ax.set_title(
    "Class Distribution Across Dataset Splits"
)

ax.legend()


plt.tight_layout()

plt.savefig(
    "reports/figures/d18_class_distribution_splits.png",
    dpi=150
)

plt.close()


# ============================================================
# FINAL HDF5 DATASET EXPORT
# ============================================================

print("\nCreating final HDF5 dataset...")


output_file = (
    "data/processed/terraspectra_dataset.h5"
)


with h5py.File(
    output_file,
    "w"
) as h5:


    for split in split_names:

        group = h5.create_group(
            split
        )


        indices = split_indices[
            split
        ]


        group.create_dataset(

            "X",

            data=X[indices],

            compression="gzip",

            compression_opts=4

        )


        if K:

            group.create_dataset(

                "X_indices",

                data=X_indices[indices],

                compression="gzip"

            )


        group.create_dataset(
            "y",
            data=y[indices]
        )


        group.create_dataset(

            "y_pixel",

            data=Y_map[indices],

            compression="gzip"

        )


        group.create_dataset(

            "valid_mask",

            data=valid_mask[indices]

        )


        group.create_dataset(

            "coords_rc",

            data=coords[indices]

        )


        group.create_dataset(

            "purity",

            data=purity[indices]

        )


    h5.create_dataset(
        "wavelengths_nm",
        data=wl
    )


    h5.attrs.update({

        "patch_size": P,

        "n_bands": B,

        "n_indices": K,

        "indices": json.dumps(idx_names),

        "n_classes": n_classes_total,

        "split_seed": int(used_seed),

        "created": str(date.today()),

        "normalization": (
            "Per-band z-score using training statistics only"
        ),

        "label_unlabelled_value": -1,

        "layout": "X: (N, bands, P, P)"

    })


print(
    "Final dataset saved:",
    output_file
)


# ============================================================
# SAVE ADDITIONAL NUMPY FILES
# ============================================================

np.save(
    "data/processed/X.npy",
    X
)


np.save(
    "data/processed/y.npy",
    y
)


np.save(
    "data/processed/coords.npy",
    coords
)


if K:

    np.save(
        "data/processed/X_indices.npy",
        X_indices
    )


# ============================================================
# DATASET METADATA
# ============================================================

metadata = {

    "project": "TerraSpectra",

    "patch_size": P,

    "bands": B,

    "wavelengths_nm": wl.tolist(),

    "indices": idx_names,

    "classes": {

        int(c): class_names.get(
            c,
            f"class_{c}"
        )

        for c in range(n_classes_total)

    },

    "total_patches": N,

    "train_patches": int(
        len(split_indices["train"])
    ),

    "validation_patches": int(
        len(split_indices["val"])
    ),

    "test_patches": int(
        len(split_indices["test"])
    ),

    "split_seed": int(used_seed),

    "block_size_patches": BLOCK_SIZE

}


with open(
    "data/metadata/dataset_metadata.json",
    "w"
) as f:

    json.dump(
        metadata,
        f,
        indent=2
    )


# ============================================================
# FINAL DATASET VALIDATION
# ============================================================

print("\nRunning final validation...")


with h5py.File(
    output_file,
    "r"
) as h5:


    for split in split_names:

        X_saved = h5[split]["X"][:]

        y_saved = h5[split]["y"][:]


        assert len(X_saved) == len(y_saved)

        assert not np.isnan(
            X_saved
        ).any()

        assert not np.isinf(
            X_saved
        ).any()


        assert (
            y_saved.min() >= 0
            and y_saved.max() < n_classes_total
        )


        print(

            f"PASS: {split.upper()}",

            "Shape:", X_saved.shape,

            "Classes:", sorted(
                set(y_saved.tolist())
            )

        )


# Check split overlap

assert not (
    set(split_indices["train"])
    & set(split_indices["val"])
)


assert not (
    set(split_indices["train"])
    & set(split_indices["test"])
)


assert not (
    set(split_indices["val"])
    & set(split_indices["test"])
)


print("\nAll validation checks passed.")


# ============================================================
# DATASET CARD
# ============================================================

with open(
    "docs/dataset_card.md",
    "w",
    encoding="utf-8"
) as f:


    f.write(
        f"# TerraSpectra Dataset Card ({date.today()})\n\n"
    )


    f.write(
        f"- Dataset: `{output_file}`\n"
    )


    f.write(
        f"- Patch size: {P} x {P}\n"
    )


    f.write(
        f"- Spectral bands: {B}\n"
    )


    f.write(
        f"- Vegetation indices: {K}\n"
    )


    f.write(
        f"- Total patches: {N}\n"
    )


    f.write(
        f"- Training patches: {len(split_indices['train'])}\n"
    )


    f.write(
        f"- Validation patches: {len(split_indices['val'])}\n"
    )


    f.write(
        f"- Testing patches: {len(split_indices['test'])}\n"
    )


    f.write(
        f"- Number of classes: {n_classes_total}\n"
    )


    f.write(
        f"- Imbalance ratio: {imbalance_ratio:.2f}\n"
    )


    f.write(
        "- Normalization: Train-only z-score\n"
    )


    f.write(
        "- Split: Spatial block-based\n"
    )


    f.write(
        "- Validation: Passed\n"
    )


# ============================================================
# PROGRESS TRACKER
# ============================================================

mark([18])


# ============================================================
# GITHUB COMMIT AND PUSH
# ============================================================

git_commit(
    "Day 16-18: patch extraction, spatial split, class balancing and HDF5 dataset"
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 65)

print("TERRASPECTRA DAY 16-18 COMPLETED")

print("=" * 65)

print("\nGenerated files:")

print("1. data/processed/terraspectra_dataset.h5")

print("2. data/processed/X.npy")

print("3. data/processed/y.npy")

print("4. data/processed/class_weights.json")

print("5. data/processed/split_indices.json")

print("6. data/processed/normalization_train_stats.npz")

print("7. data/metadata/dataset_metadata.json")

print("8. docs/dataset_card.md")

print("9. reports/figures/d16_sample_patches.png")

print("10. reports/figures/d17_spatial_split.png")

print("11. reports/figures/d18_class_distribution_splits.png")

print("\nGit commit and push attempted.")

print("\nDAY 16-18 IMPLEMENTATION FINISHED!")