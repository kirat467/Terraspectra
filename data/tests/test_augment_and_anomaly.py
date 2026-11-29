import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anomaly_export as ae  # noqa: E402
import augment  # noqa: E402
from spectral_simulator import WAVELENGTHS_NM, leaf_spectrum  # noqa: E402


# ---------- augment ----------
def test_copies_and_labels():
    X = np.random.default_rng(0).normal(size=(10, 9, 9, 20)).astype(np.float32)
    y = np.arange(10) % 3
    Xa, ya = augment.augment(X, y, copies=2)
    assert Xa.shape == (30, 9, 9, 20) and np.array_equal(Xa[:10], X) and np.array_equal(ya, np.tile(y, 3))


def test_noise_has_requested_size_and_is_repeatable():
    X = np.zeros((200, 9, 9, 20), dtype=np.float32)
    a, _ = augment.augment(X, np.zeros(200), noise_std=0.1, brightness=0, copies=1, seed=3)
    b, _ = augment.augment(X, np.zeros(200), noise_std=0.1, brightness=0, copies=1, seed=3)
    assert a[200:].std() == pytest.approx(0.1, abs=0.005) and np.array_equal(a, b)


def test_brightness_scales_a_whole_patch_equally():
    X = np.ones((5, 4, 4, 6), dtype=np.float32)
    a, _ = augment.augment(X, np.zeros(5), noise_std=0, brightness=0.2, copies=1)
    for p in a[5:]:
        assert np.allclose(p, p.flat[0]) and 0.8 <= p.flat[0] <= 1.2


def test_band_dropout_zeroes_the_same_components_across_the_patch():
    X = np.ones((50, 3, 3, 20), dtype=np.float32)
    a, _ = augment.augment(X, np.zeros(50), noise_std=0, brightness=0, drop_fraction=0.25, copies=1)
    dropped = a[50:][:, 0, 0, :] == 0
    assert np.array_equal(a[50:][:, 1, 2, :] == 0, dropped) and 0.15 < dropped.mean() < 0.35


@pytest.mark.parametrize("kw", [{"noise_std": -1}, {"drop_fraction": 1.0}, {"copies": -1}])
def test_bad_settings(kw):
    with pytest.raises(ValueError):
        augment.augment(np.zeros((2, 3)), np.zeros(2), **kw)


# ---------- anomaly export ----------
def tiny_scenes(path, n_dates=3):
    import h5py

    wl = WAVELENGTHS_NM
    sev = np.zeros((8, 8)); sev[:3, :3] = 0.8
    with h5py.File(path, "w") as h:
        h.attrs["scale_factor"] = 10000
        h.create_dataset("wavelengths_nm", data=wl)
        for t in range(n_dates):
            s = sev * (t + 1) / n_dates
            cube = leaf_spectrum(s.ravel()).reshape(8, 8, -1)
            h.create_dataset(f"cube/2026-10-0{t + 1}", data=np.round(cube * 10000).astype(np.uint16))
            h.create_dataset(f"severity/2026-10-0{t + 1}", data=s)
            lab = np.zeros((8, 8), dtype=np.int8); lab[s >= 0.08] = 1; lab[s >= 0.45] = 2
            h.create_dataset(f"label/2026-10-0{t + 1}", data=lab)


def test_export_signals_move_in_the_right_direction(tmp_path):
    tiny_scenes(tmp_path / "s.h5")
    summary, sig = ae.export(tmp_path / "s.h5", tmp_path / "out")
    assert sig["ndvi"]["outbreak"][-1] < sig["ndvi"]["outbreak"][0] and abs(sig["ndvi"]["healthy"][-1] - sig["ndvi"]["healthy"][0]) < 0.01
    assert sig["red_edge"]["outbreak"][-1] < sig["red_edge"]["healthy"][-1]
    assert sig["water"]["outbreak"][-1] < sig["water"]["healthy"][-1]
    assert summary["outbreak_pixels"] == 9 and len(summary["top_bands"]) == 10
    assert (tmp_path / "out" / "band_difference.csv").exists() and (tmp_path / "out" / "anomaly_table.csv").exists()


def test_signals_added_to_risk_index_and_dates_checked(tmp_path):
    import json

    tiny_scenes(tmp_path / "s.h5")
    idx = tmp_path / "risk_index.json"
    idx.write_text(json.dumps({"dates": ["2026-10-01", "2026-10-02", "2026-10-03"], "history": []}))
    ae.export(tmp_path / "s.h5", tmp_path / "out", idx)
    assert set(json.loads(idx.read_text())["signals"]) == {"ndvi", "red_edge", "water"}
    idx.write_text(json.dumps({"dates": ["2030-01-01"], "history": []}))
    with pytest.raises(ValueError):
        ae.export(tmp_path / "s.h5", tmp_path / "out", idx)


def test_band_difference_ranks_biggest_relative_change_first():
    h = np.ones((5, 4)); o = np.ones((5, 4)); o[:, 2] = 3.0
    rows = ae.band_difference(h, o, np.array([400, 500, 600, 700.0]))
    assert [r["rank"] for r in rows][2] == 1 and rows[2]["relative_difference_pct"] == pytest.approx(200, abs=1e-3)


def test_groups_need_both_classes():
    lab = np.zeros((2, 4, 4), dtype=np.int8)
    with pytest.raises(ValueError):
        ae.groups(np.zeros((4, 4)), lab)
