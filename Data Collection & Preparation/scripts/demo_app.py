"""TerraSpectra data explorer (final project demo).

Run:  streamlit run scripts/demo_app.py
"""
import json
import os

import h5py
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
H5 = "data/processed/terraspectra_dataset.h5"
st.set_page_config(page_title="TerraSpectra Data Explorer", layout="wide")
st.title("TerraSpectra: Hyperspectral Crop Disease Forecasting")
st.caption("Data collection and preparation: dataset explorer")

if not os.path.exists(H5):
    st.error("Dataset not found. Run the pipeline first (python scripts/run_all.py).")
    st.stop()


def jl(p):
    """Read a JSON file or return {}."""
    return json.load(open(p)) if os.path.exists(p) else {}


meta, scene = jl("data/metadata/dataset_metadata.json"), jl("data/metadata/scene_metadata.json")
classes = {int(k): v for k, v in meta.get("classes", {}).items()}
with h5py.File(H5, "r") as f:
    wl = f["wavelengths_nm"][:]
    attrs = {k: f.attrs[k] for k in f.attrs}
    sizes = {s: int(f[s]["y"].shape[0]) for s in ("train", "val", "test")}


@st.cache_data
def labels_of(split):
    """Patch labels of a split."""
    with h5py.File(H5, "r") as f:
        return f[split]["y"][:]


@st.cache_data
def class_spectra(max_patches=1500):
    """Mean normalized spectrum per class from the train split."""
    out = {}
    with h5py.File(H5, "r") as f:
        g = f["train"]
        y = g["y"][:]
        for c in np.unique(y):
            idx = np.sort(np.where(y == c)[0][:max_patches]).tolist()
            X = g["X"][idx]
            vm = g["valid_mask"][idx][:, None].astype("float32")
            out[int(c)] = ((X * vm).sum(axis=(0, 2, 3)) / (vm.sum() + 1e-8)).astype("float32")
    return out


def up(a, target=240):
    """Enlarge a small 2-D/3-D array by pixel repetition so patches are readable on screen."""
    k = max(1, target // max(a.shape[0], 1))
    return np.repeat(np.repeat(a, k, axis=0), k, axis=1)


def stretch(a):
    """Contrast stretch to 0..1."""
    lo, hi = np.percentile(a, (2, 98))
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


tabs = st.tabs(["Overview", "Class spectra", "Patch viewer", "Weather", "Baselines"])

with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train patches", sizes["train"]); c2.metric("Val patches", sizes["val"])
    c3.metric("Test patches", sizes["test"]); c4.metric("Classes", len(classes))
    st.write(f"Source data: **{scene.get('dataset', 'unknown')}** | bands: {len(wl)} | wavelengths {wl.min():.0f}-{wl.max():.0f} nm | "
             f"patch size {attrs.get('patch_size')}")
    rows = []
    for s in ("train", "val", "test"):
        cnt = np.bincount(labels_of(s), minlength=max(len(classes), 1))
        rows += [{"split": s, "class": classes.get(c, f"class_{c}"), "patches": int(n)} for c, n in enumerate(cnt)]
    st.bar_chart(pd.DataFrame(rows).pivot(index="class", columns="split", values="patches"))
    for fg in ("d17_spatial_split", "d15_label_alignment"):
        if os.path.exists(f"reports/figures/{fg}.png"):
            st.image(f"reports/figures/{fg}.png", caption=fg)

with tabs[1]:
    spec = class_spectra()
    pick = st.multiselect("Classes", sorted(spec), default=sorted(spec)[:6], format_func=lambda c: classes.get(c, f"class_{c}"))
    fig, ax = plt.subplots(figsize=(10, 4))
    for c in pick:
        ax.plot(wl, spec[c], label=classes.get(c, f"class_{c}"))
    ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("z-score"); ax.legend(fontsize=7, ncol=3)
    st.pyplot(fig)

with tabs[2]:
    split = st.selectbox("Split", ["train", "val", "test"])
    y = labels_of(split)
    cls = st.selectbox("Class", sorted(np.unique(y)), format_func=lambda c: classes.get(c, f"class_{c}"))
    ids = np.where(y == cls)[0]
    k = st.slider("Patch", 0, max(len(ids) - 1, 0), 0)
    i = int(ids[k])
    with h5py.File(H5, "r") as f:
        g = f[split]
        X, ypix, vm = g["X"][i], g["y_pixel"][i], g["valid_mask"][i]
        Xi = g["X_indices"][i] if "X_indices" in g else None
    nb = lambda nm: int(np.argmin(np.abs(wl - nm)))
    fc = np.dstack([stretch(X[nb(850)]), stretch(X[nb(650)]), stretch(X[nb(550)])])
    cols = st.columns(3 if Xi is None else 4)
    cols[0].image(up(fc), caption="False colour (NIR-R-G)", clamp=True)
    cols[1].image(up(np.where(ypix >= 0, 255, 60).astype("uint8")), caption="Labelled pixels (white)")
    cols[2].image(up((vm * 255).astype("uint8")), caption="Valid pixel mask")
    if Xi is not None:
        names = json.loads(attrs.get("indices", "[]")) if isinstance(attrs.get("indices"), str) else []
        j = st.selectbox("Vegetation index", range(Xi.shape[0]), format_func=lambda q: names[q] if q < len(names) else str(q))
        cols[3].image(up(stretch(Xi[j])), caption="Index (normalized)", clamp=True)

with tabs[3]:
    p = "data/metadata/weather_daily.csv"
    if os.path.exists(p):
        w = pd.read_csv(p, parse_dates=["date"]).set_index("date")
        st.line_chart(w[["temp_mean", "humidity"]])
        st.bar_chart(w["rain_mm"])
        if "favourable_7d" in w:
            st.line_chart(w["favourable_7d"])
            st.caption("favourable_7d = days in the last 7 with 15-30 C and humidity above 80 % (generic fungal-risk proxy)")
    else:
        st.info("weather_daily.csv not found (the weather download needs internet).")

with tabs[4]:
    p = "data/metadata/baseline_results.csv"
    if os.path.exists(p):
        st.dataframe(pd.read_csv(p))
        lk = jl("data/metadata/leakage_demo.json")
        if lk:
            st.write(f"Random split accuracy {lk['random_split']['accuracy']:.3f} vs spatial split {lk['spatial_split']['accuracy']:.3f}")
        for fg in ("d23_leakage_demo", "d23_band_importance", "d23_confusion_matrix"):
            if os.path.exists(f"reports/figures/{fg}.png"):
                st.image(f"reports/figures/{fg}.png", caption=fg)
        st.caption("Baselines only validate the dataset; they are not the project's final model.")
    else:
        st.info("Run scripts/08_baseline_validation.py first.")
