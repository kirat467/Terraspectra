"""Load the hyperspectral scene the pipeline should work on.

Priority:
  1. real EMIT crop prepared by scripts/real_data_1_download_emit.py
  2. raw EMIT netCDF file in data/raw/emit
  3. Indian Pines benchmark (used to test the pipeline)
"""
import glob
import json
import os

import numpy as np


def _real_scene():
    p = "data/interim/real_scene_cube.npy"
    if not os.path.exists(p):
        return None
    meta = {}
    if os.path.exists("data/interim/real_scene_meta.json"):
        meta = json.load(open("data/interim/real_scene_meta.json"))
    return dict(name="EMIT_real", sensor="EMIT", cube=np.load(p).astype("float32"),
                wl=np.load("data/interim/real_scene_wl.npy"), gt=None,
                good=np.load("data/interim/real_scene_good.npy"), meta=meta)


def _emit_netcdf(crop_size):
    files = glob.glob("data/raw/emit/*.nc")
    if not files:
        return None
    import xarray as xr
    p = files[0]
    ds = xr.open_dataset(p)
    refl = ds["reflectance"]
    bp = xr.open_dataset(p, group="sensor_band_parameters")
    wl = bp["wavelengths"].values.astype("float32")
    good = bp["good_wavelengths"].values.astype(bool) if "good_wavelengths" in bp else np.ones(len(wl), bool)
    H, W = refl.shape[0], refl.shape[1]
    r0, c0 = max(0, H // 2 - crop_size // 2), max(0, W // 2 - crop_size // 2)
    sub = refl[r0:r0 + crop_size, c0:c0 + crop_size, :].values.astype("float32")
    sub[sub <= -9990] = np.nan
    return dict(name=os.path.basename(p), sensor="EMIT", cube=np.transpose(sub, (2, 0, 1)), wl=wl, gt=None,
                good=good, meta={"full_shape_HWB": [int(H), int(W), int(refl.shape[2])]})


def _indian_pines():
    cp, gp = "data/interim/indian_pines_cube.npy", "data/interim/indian_pines_gt.npy"
    if os.path.exists(cp) and os.path.exists(gp):
        cube, gt = np.load(cp), np.load(gp)
    else:
        import scipy.io as sio
        mp = "data/raw/indian_pines/Indian_pines_corrected.mat"
        gm = "data/raw/indian_pines/Indian_pines_gt.mat"
        if not (os.path.exists(mp) and os.path.exists(gm)):
            return None
        cube = np.transpose(sio.loadmat(mp)["indian_pines_corrected"], (2, 0, 1)).astype("float32")
        gt = sio.loadmat(gm)["indian_pines_gt"].astype("int32")
    wl = np.linspace(400, 2500, cube.shape[0]).astype("float32")      # approximate wavelengths
    return dict(name="Indian_Pines", sensor="INDIAN_PINES", cube=cube.astype("float32"), wl=wl, gt=gt,
                good=np.ones(cube.shape[0], bool), meta={"note": "wavelengths approximate (linspace 400-2500 nm)"})


def load_scene(crop_size=512):
    """Return dict(name, sensor, cube (B,H,W), wl, gt or None, good, meta)."""
    for fn in (_real_scene, lambda: _emit_netcdf(crop_size), _indian_pines):
        d = fn()
        if d is not None:
            print(f"Using scene: {d['name']}  cube (B,H,W) = {d['cube'].shape}")
            return d
    raise SystemExit("No scene found. Run scripts/01_find_data_sources.py (Indian Pines test data) "
                     "or scripts/real_data_1_download_emit.py (real EMIT scene) first.")
