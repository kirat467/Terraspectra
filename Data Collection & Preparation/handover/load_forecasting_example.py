"""Load the forecasting table (run from the folder that contains forecasting_table.csv)."""
import pandas as pd

NDVI_FEATURES = ["ndvi", "ndvi_prev", "ndvi_delta", "days_since_prev", "doy", "ndvi_std"]
WEATHER_FEATURES = ["temp_7d", "temp_range_7d", "humidity_7d", "rain_7d", "rain_14d", "solar_7d", "favourable_7d", "favourable_14d"]
TARGET_REG, TARGET_CLS = "target_delta", "target_drop"
# NEVER use as features (they contain future information): ndvi_next, days_to_next, target_delta, target_drop


def load(path="forecasting_table.csv"):
    """Read the table and add `next_date` (the date of the next observation)."""
    t = pd.read_csv(path, parse_dates=["date"])
    t["next_date"] = t["date"] + pd.to_timedelta(t["days_to_next"], unit="D")
    return t


def temporal_splits(t):
    """Return train (purged), val, test and train+val (purged). Rows whose next observation falls in the evaluation period are removed."""
    tr, va, te = (t[t["split"] == s] for s in ("train", "val", "test"))
    tr_purged = tr[tr["next_date"] <= va["date"].min()]
    trva = pd.concat([tr, va])
    trva_purged = trva[trva["next_date"] <= te["date"].min()]
    return tr_purged, va, te, trva_purged


if __name__ == "__main__":
    t = load()
    tr, va, te, trva = temporal_splits(t)
    feats = [c for c in NDVI_FEATURES + WEATHER_FEATURES if c in t.columns]
    print("rows", len(t), "| train", len(tr), "val", len(va), "test", len(te))
    print("features:", feats)
    print("Baseline to beat: persistence (predict delta = 0). Report MAE with a date-block bootstrap CI.")
