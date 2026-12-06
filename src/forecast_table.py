"""Build the forecasting table from NDVI observations (cell, date) and weather.

Every feature of a row uses only information available up to the row's date. The target is what happens at the
NEXT observation of the same cell. Splits are by date (train = earliest, test = latest).
"""
import numpy as np
import pandas as pd


def weather_features(weather):
    """Backward-looking rolling weather features from a daily DataFrame (temp_mean/max/min, humidity, rain_mm, solar_rad)."""
    wf = pd.DataFrame(index=weather.index)
    wf["temp_7d"] = weather["temp_mean"].rolling(7, min_periods=4).mean()
    wf["temp_range_7d"] = (weather["temp_max"] - weather["temp_min"]).rolling(7, min_periods=4).mean()
    wf["humidity_7d"] = weather["humidity"].rolling(7, min_periods=4).mean()
    wf["rain_7d"] = weather["rain_mm"].rolling(7, min_periods=4).sum()
    wf["rain_14d"] = weather["rain_mm"].rolling(14, min_periods=7).sum()
    wf["solar_7d"] = weather["solar_rad"].rolling(7, min_periods=4).mean()
    fav = ((weather["temp_mean"].between(15, 30)) & (weather["humidity"] > 80)).astype(int)
    wf["favourable_7d"] = fav.rolling(7, min_periods=4).sum()
    wf["favourable_14d"] = fav.rolling(14, min_periods=7).sum()
    return wf


def build_table(obs, wf=None, drop_thresh=0.10):
    """obs: columns date, cell, ndvi (optional ndvi_std). Returns the forecasting table with a `split` column."""
    frames = []
    for _, g in obs.sort_values("date").groupby("cell"):
        g = g.copy()
        g["ndvi_prev"] = g["ndvi"].shift(1)
        g["days_since_prev"] = (g["date"] - g["date"].shift(1)).dt.days
        g["ndvi_delta"] = g["ndvi"] - g["ndvi_prev"]
        g["ndvi_next"] = g["ndvi"].shift(-1)
        g["days_to_next"] = (g["date"].shift(-1) - g["date"]).dt.days
        g["target_delta"] = g["ndvi_next"] - g["ndvi"]                              # regression target
        g["target_drop"] = (g["target_delta"] < -drop_thresh).astype(float)         # stress PROXY, not a disease label
        frames.append(g)
    tab = pd.concat(frames, ignore_index=True)
    if wf is not None:
        tab = tab.merge(wf, left_on="date", right_index=True, how="left")
    tab["doy"] = tab["date"].dt.dayofyear
    tab = tab.dropna(subset=["target_delta", "ndvi_prev"]).reset_index(drop=True)
    dates = sorted(tab["date"].unique())
    n = len(dates)
    if n < 6:
        raise ValueError(f"Only {n} usable dates; need at least 6 for a temporal train/val/test split")
    i1 = max(int(n * 0.70) - 1, 0)
    i2 = min(max(int(n * 0.85) - 1, i1 + 1), n - 2)
    cut1, cut2 = dates[i1], dates[i2]
    tab["split"] = np.where(tab["date"] <= cut1, "train", np.where(tab["date"] <= cut2, "val", "test"))
    return tab
