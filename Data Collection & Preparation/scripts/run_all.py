"""Run the whole pipeline in order, with timing and a log.

  python scripts/run_all.py                  # processing steps only (no downloads / logins)
  python scripts/run_all.py --with-network   # also steps 1 and 9 (Earthdata login / Planetary Computer)
  python scripts/run_all.py --start 5        # begin from step 5
  python scripts/run_all.py --list           # show the steps

For a REAL EMIT scene run scripts/real_data_1_download_emit.py first (see README).
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

STEPS = [
    ("scripts/01_find_data_sources.py", True, "search scenes + Indian Pines test data"),
    ("scripts/02_inspect_and_eda.py", False, "metadata and EDA"),
    ("scripts/03_clean_and_reproject.py", False, "bad bands, masks, gap filling, reprojection"),
    ("scripts/04_normalize_and_smooth.py", False, "normalization comparison and smoothing"),
    ("scripts/05_features_weather_labels.py", False, "indices, weather, label alignment"),
    ("scripts/06_build_final_dataset.py", False, "patches, spatial split, final dataset"),
    ("scripts/07_documentation.py", False, "data dictionary, report, reproducibility check"),
    ("scripts/08_baseline_validation.py", False, "baseline validation"),
    ("scripts/09_ndvi_timeseries.py", True, "Sentinel-2 NDVI time series + forecasting table"),
    ("scripts/10_forecast_baselines.py", False, "forecasting baselines"),
    ("scripts/11_report_and_slides.py", False, "Word report and PowerPoint"),
    ("scripts/12_handover_package.py", False, "handover zip and manifest"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--with-network", action="store_true")
ap.add_argument("--start", type=int, default=1)
ap.add_argument("--list", action="store_true")
a = ap.parse_args()
if a.list:
    for i, (s, net, d) in enumerate(STEPS, 1):
        print(f"{i:2d}. {s}  {'[network]' if net else ''}  {d}")
    sys.exit(0)

os.makedirs("logs", exist_ok=True)
log = open("logs/run_all.log", "a", encoding="utf-8")


def say(msg):
    """Print a timestamped line and append it to logs/run_all.log."""
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line)
    log.write(line + "\n")
    log.flush()


for i, (script, net, desc) in enumerate(STEPS, 1):
    if i < a.start:
        continue
    if net and not a.with_network:
        say(f"SKIP {i}. {script} (network step; use --with-network)")
        continue
    if script.endswith("10_forecast_baselines.py") and not os.path.exists("data/processed/forecasting_table.csv"):
        say(f"SKIP {i}. {script} (no forecasting table; run step 9 with --with-network)")
        continue
    say(f"START {i}. {script} - {desc}")
    t0 = time.time()
    rc = subprocess.run([sys.executable, script]).returncode
    say(f"{'DONE ' if rc == 0 else 'FAIL '} {i}. {script} in {time.time() - t0:.0f}s (exit {rc})")
    if rc != 0:
        say(f"Stopped. Fix the error above and re-run with --start {i}")
        sys.exit(rc)
say("ALL STEPS FINISHED")
