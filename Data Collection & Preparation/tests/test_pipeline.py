"""Unit tests with synthetic data (no real data needed). Run: pytest tests -q"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.cleaning import bad_band_indices, clip_reflectance, fill_nan_spectral, local_noise_bands, noisy_bands, remove_bands
from src.forecast_table import build_table, weather_features
from src.indices import compute_indices, ndvi
from src.patches import make_patches
from src.preprocessing import normalize, smooth_spectra
from src.split import spatial_block_split
from src.validate import validate_dataset

RNG = np.random.default_rng(0)


def test_bad_band_removal():
    wl = np.arange(400, 2500, 10.0)
    cube = RNG.random((len(wl), 4, 4)).astype("float32")
    bad = bad_band_indices(wl, [[1340, 1470], [1790, 1990]])
    assert len(bad) > 0
    c2, wl2, keep = remove_bands(cube, wl, bad)
    assert c2.shape[0] == len(wl) - len(bad) == len(wl2) == len(keep)
    assert not np.any((wl2 >= 1340) & (wl2 <= 1470)) and not np.any((wl2 >= 1790) & (wl2 <= 1990))


def test_noisy_band_detected():
    cube = RNG.normal(0.3, 0.01, (50, 8, 8)).astype("float32")
    cube[10] = RNG.normal(0.3, 1.0, (8, 8))
    assert 10 in noisy_bands(cube)
    sample = np.tile(np.linspace(0.1, 0.5, 60)[:, None], (1, 200)) + RNG.normal(0, 0.002, (60, 200))
    sample[25] += RNG.normal(0, 0.2, 200)
    assert 25 in local_noise_bands(sample)


def test_clip_reflectance_range():
    out = clip_reflectance(np.array([-5.0, 5000.0, 20000.0]), scale=10000)
    assert out.min() >= 0.0 and out.max() <= 1.0 and abs(out[1] - 0.5) < 1e-6


def test_fill_nan_spectral_interpolates():
    cube = np.tile(np.arange(10, dtype="float32")[:, None, None], (1, 2, 2))
    cube[4, 0, 0] = np.nan
    out = fill_nan_spectral(cube.copy())
    assert not np.isnan(out).any() and abs(out[4, 0, 0] - 4.0) < 1e-5


def test_normalize_per_band_and_minmax():
    cube = (RNG.random((5, 20, 20)) * 3 + 2).astype("float32")
    z = normalize(cube, "per_band")
    assert np.abs(z.mean(axis=(1, 2))).max() < 1e-5 and np.abs(z.std(axis=(1, 2)) - 1).max() < 1e-3
    m = normalize(cube, "minmax")
    assert m.min() >= -1e-6 and m.max() <= 1 + 1e-6


def test_smoothing_reduces_noise_and_keeps_nan():
    x = np.sin(np.linspace(0, 6, 100))
    noisy = x + RNG.normal(0, 0.1, 100)
    cube = np.tile(noisy[:, None, None], (1, 3, 3)).astype("float32")
    sm = smooth_spectra(cube, 9, 2)
    assert np.abs(sm[:, 0, 0] - x).mean() < np.abs(noisy - x).mean()
    cube[:, 1, 1] = np.nan
    sm2 = smooth_spectra(cube, 9, 2)
    assert np.isnan(sm2[:, 1, 1]).all() and not np.isnan(sm2[:, 0, 0]).any()


def test_ndvi_and_index_set():
    wl = np.array([470.0, 670.0, 800.0])
    cube = np.zeros((3, 2, 2))
    cube[1], cube[2] = 0.1, 0.5
    assert np.allclose(ndvi(cube, wl), 0.4 / 0.6, atol=1e-4)
    wl2 = np.arange(400, 2500, 10.0)
    ind = compute_indices(RNG.random((len(wl2), 3, 3)), wl2)
    assert {"NDVI", "PRI", "RE_NDVI", "NDRE", "EVI", "NDWI", "SIPI"} == set(ind)
    assert "NDWI" not in compute_indices(RNG.random((3, 2, 2)), wl)      # 1240 nm not covered -> skipped


def test_patches_shapes_and_filters():
    cube = RNG.random((4, 64, 64)).astype("float32")
    labels = np.zeros((64, 64), dtype="int32")
    X, y, coords = make_patches(cube, labels, size=32, stride=32)
    assert X.shape == (4, 4, 32, 32) and (y == 0).all() and len(set(map(tuple, coords.tolist()))) == 4
    c2 = cube.copy()
    c2[:, :32, :32] = np.nan
    assert make_patches(c2, labels, size=32, stride=32)[0].shape[0] == 3
    l2 = labels.copy()
    l2[32:, 32:] = -1
    assert make_patches(cube, l2, size=32, stride=32)[0].shape[0] == 3


def _grid_coords():
    return np.array([(i * 8, j * 8) for i in range(16) for j in range(16)])


def test_spatial_split_no_leakage_and_deterministic():
    coords = _grid_coords()
    idx = spatial_block_split(coords, 8, block_size_patches=4, ratios=(0.5, 0.25, 0.25), seed=1)
    assert np.array_equal(np.sort(np.concatenate(list(idx.values()))), np.arange(len(coords)))
    owner = {}
    for name, ids in idx.items():
        for i in ids:
            r, c = coords[i]
            owner.setdefault((r // 32, c // 32), set()).add(name)
    assert all(len(v) == 1 for v in owner.values()), "a spatial block is shared between splits"
    a = spatial_block_split(coords, 8, 4, (0.7, 0.15, 0.15), seed=42)
    b = spatial_block_split(coords, 8, 4, (0.7, 0.15, 0.15), seed=42)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_validate_dataset_catches_problems():
    X = RNG.random((6, 3, 4, 4)).astype("float32")
    y = np.array([0, 1, 0, 1, 0, 1])
    validate_dataset(X, y, {"train": [0, 1, 2], "val": [3, 4], "test": [5]})
    X2 = X.copy()
    X2[0, 0, 0, 0] = np.nan
    with pytest.raises(AssertionError):
        validate_dataset(X2, y, {"train": [0, 1, 2], "val": [3, 4], "test": [5]})
    with pytest.raises(AssertionError):
        validate_dataset(X, y, {"train": [0, 1], "val": [1, 2], "test": [5]})


def _synthetic_obs(n_dates=30, n_cells=4):
    dates = pd.date_range("2025-11-05", periods=n_dates, freq="6D")
    rows = [{"date": d, "cell": c, "ndvi": 0.3 + 0.01 * i + 0.02 * c} for c in range(n_cells) for i, d in enumerate(dates)]
    return pd.DataFrame(rows)


def test_forecast_table_targets_and_temporal_split():
    obs = _synthetic_obs()
    tab = build_table(obs)
    # target = next observation minus now, within the same cell
    g = obs[obs["cell"] == 1].sort_values("date").reset_index(drop=True)
    row = tab[(tab["cell"] == 1) & (tab["date"] == g["date"][5])].iloc[0]
    assert abs(row["target_delta"] - (g["ndvi"][6] - g["ndvi"][5])) < 1e-9
    assert abs(row["ndvi_prev"] - g["ndvi"][4]) < 1e-9
    tr, va, te = (tab[tab["split"] == s]["date"] for s in ("train", "val", "test"))
    assert len(tr) and len(va) and len(te) and tr.max() < va.min() <= va.max() < te.min()
    assert tab["target_delta"].notna().all()
    with pytest.raises(ValueError):
        build_table(_synthetic_obs(n_dates=5))


def test_weather_features_look_backwards_only():
    days = pd.date_range("2025-11-01", periods=30)
    w = pd.DataFrame({"temp_mean": 20.0, "temp_max": 25.0, "temp_min": 15.0, "humidity": 85.0, "rain_mm": 1.0, "solar_rad": 15.0}, index=days)
    wf = weather_features(w)
    assert abs(wf["rain_7d"].iloc[10] - 7.0) < 1e-9
    w2 = w.copy()
    w2.loc[days[20]:, "rain_mm"] = 100.0                       # change the FUTURE ...
    assert abs(weather_features(w2)["rain_7d"].iloc[10] - wf["rain_7d"].iloc[10]) < 1e-9    # ... earlier rows must not change


H5 = os.path.join(ROOT, "data", "processed", "terraspectra_dataset.h5")


@pytest.mark.skipif(not os.path.exists(H5), reason="final dataset not built yet")
def test_final_dataset_integrity():
    import h5py
    with h5py.File(H5, "r") as f:
        n_classes = int(f.attrs["n_classes"])
        sizes, coords = {}, {}
        for s in ("train", "val", "test"):
            g = f[s]
            y = g["y"][:]
            assert g["X"].shape[0] == len(y)
            if len(y):
                assert y.min() >= 0 and y.max() < n_classes
                assert np.isfinite(g["X"][: min(len(y), 200)]).all()
            sizes[s] = len(y)
            coords[s] = set(map(tuple, g["coords_rc"][:].tolist()))
        assert sizes["train"] > 0
        assert not (coords["train"] & coords["val"]) and not (coords["train"] & coords["test"]) and not (coords["val"] & coords["test"])
        X, vm = f["train"]["X"][:300], f["train"]["valid_mask"][:300]
        w = vm[:, None].astype("float64")
        mean = (X * w).sum(axis=(0, 2, 3)) / (w.sum(axis=(0, 2, 3)) + 1e-8)
        assert np.abs(mean).mean() < 0.5, "train data does not look z-score normalized"
