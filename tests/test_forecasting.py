"""Checks on the built forecasting table (skipped until step 9 has produced it). Run: pytest tests -q"""
import os

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, "data", "processed", "forecasting_table.csv")
L = os.path.join(ROOT, "data", "processed", "ndvi_timeseries_long.csv")
pytestmark = pytest.mark.skipif(not os.path.exists(T), reason="forecasting table not built yet")


def tab():
    return pd.read_csv(T, parse_dates=["date"])


def test_temporal_split_is_ordered():
    t = tab()
    tr, va, te = (t[t["split"] == s]["date"] for s in ("train", "val", "test"))
    assert len(tr) and len(va) and len(te)
    assert tr.max() < va.min() <= va.max() < te.min()


def test_ndvi_range_and_no_missing_targets():
    t = tab()
    assert t["ndvi"].between(-1, 1).all()
    assert t["target_delta"].notna().all() and t["ndvi_prev"].notna().all()
    assert (t["days_to_next"] > 0).all()


@pytest.mark.skipif(not os.path.exists(L), reason="long NDVI file missing")
def test_target_equals_next_observation_minus_now():
    t = tab()
    lg = pd.read_csv(L, parse_dates=["date"]).sort_values(["cell", "date"])
    lg["next"] = lg.groupby("cell")["ndvi"].shift(-1)
    m = t.merge(lg[["cell", "date", "next"]], on=["cell", "date"])
    assert len(m) == len(t)
    assert np.allclose(m["ndvi_next"], m["next"], atol=1e-6)
    assert np.allclose(m["target_delta"], m["ndvi_next"] - m["ndvi"], atol=1e-6)
