"""Anomaly export: how the spectrum of the outbreak differs from healthy crop, band by band and scan by scan.

Reads the simulated scenes (data/generated/scenes.h5) and writes
  docs/anomaly_table.csv       one row per scan and group (healthy, outbreak): pixels, NDVI, red edge position (nm), leaf water index
  docs/band_difference.csv     every band at the last scan: healthy mean, outbreak mean, difference, relative difference, rank
  docs/anomaly_summary.json    the ten most different bands, and the average difference in the red edge, chlorophyll and water regions
and optionally adds a `signals` block to a dashboard risk_index.json, which the sidebar's "Spectral signals" chart reads.

Groups:  outbreak = crop pixels that are visibly stressed (severity >= 0.45) on the LAST scan, followed back through the earlier scans;
         healthy  = crop pixels that are never stressed on any scan (label 0 throughout).
Leaf water index = R860 / R1650 (equal to (1 + NDII) / (1 - NDII)); it falls as leaves lose water.

    python data/anomaly_export.py --risk-index frontend/public/data/risk_cnn/risk_index.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spectral_simulator import VISIBLE_STRESS, band_index, ndvi, red_edge_position, swir_water_index  # noqa: E402

REGIONS = {"red edge (680-780 nm)": (680, 780), "chlorophyll (500-680 nm)": (500, 680), "leaf water (950-1000, 1150-1250, 1500-1750 nm)": None}
WATER_WINDOWS = [(950, 1000), (1150, 1250), (1500, 1750)]


def groups(severity_last, label_stack, valid=None):
    """Boolean masks (outbreak, healthy) from the last scan's severity and the label stack (T, H, W).

    `valid` (H, W) removes pixels that are not leaf canopy, such as ponds, which the simulator labels like the crop around them.
    """
    crop = (label_stack >= 0).all(axis=0)
    if valid is not None:
        crop = crop & valid
    outbreak = crop & (severity_last >= VISIBLE_STRESS)
    healthy = crop & (label_stack.max(axis=0) == 0)
    if not outbreak.any() or not healthy.any():
        raise ValueError("Need both outbreak and healthy pixels")
    return outbreak, healthy


def water_index(cube, wavelengths):
    n = swir_water_index(cube, wavelengths)
    return (1 + n) / (1 - n)


def group_means(spectra, wavelengths):
    """Mean NDVI, red edge position and leaf water index of a (pixels, bands) array."""
    return {"ndvi": float(ndvi(spectra, wavelengths).mean()), "red_edge_nm": float(red_edge_position(spectra, wavelengths).mean()),
            "water_index": float(water_index(spectra, wavelengths).mean())}


def band_difference(healthy_spectra, outbreak_spectra, wavelengths):
    """Per band: means, difference (outbreak minus healthy) and relative difference in percent, plus a rank by size of the relative difference."""
    h, o = healthy_spectra.mean(axis=0), outbreak_spectra.mean(axis=0)
    rel = (o - h) / (h + 1e-9) * 100
    rank = np.empty(len(h), dtype=int)
    rank[np.argsort(-np.abs(rel))] = np.arange(1, len(h) + 1)
    return [{"wavelength_nm": float(w), "healthy": float(a), "outbreak": float(b), "difference": float(b - a), "relative_difference_pct": float(r), "rank": int(k)}
            for w, a, b, r, k in zip(wavelengths, h, o, rel, rank)]


def region_summary(rows):
    def mean_abs(pred):
        sel = [abs(r["relative_difference_pct"]) for r in rows if pred(r["wavelength_nm"])]
        return round(float(np.mean(sel)), 2) if sel else None

    return {"red edge (680-780 nm)": mean_abs(lambda w: 680 <= w <= 780), "chlorophyll (500-680 nm)": mean_abs(lambda w: 500 <= w < 680),
            "leaf water windows": mean_abs(lambda w: any(a <= w <= b for a, b in WATER_WINDOWS)),
            "near infrared plateau (780-1300 nm)": mean_abs(lambda w: 780 < w <= 1300 and not any(a <= w <= b for a, b in WATER_WINDOWS))}


def signals_block(table, dates):
    """The structure the dashboard reads: {key: {label, unit, healthy: [...], outbreak: [...]}} with one value per date."""
    pick = lambda group, key, digits: [round(r[key], digits) for d in dates for r in table if r["date"] == d and r["group"] == group]
    out = {}
    for key, label, unit, digits in [("ndvi", "Greenness (NDVI)", "", 3), ("red_edge_nm", "Red-edge position", "nm", 1), ("water_index", "Leaf water index (R860/R1650)", "", 3)]:
        out[{"red_edge_nm": "red_edge", "water_index": "water"}.get(key, key)] = {"label": label, "unit": unit, "healthy": pick("healthy", key, digits), "outbreak": pick("outbreak", key, digits)}
    return out


def export(scenes, out_dir, risk_index=None):
    import h5py

    with h5py.File(scenes) as h:
        dates = sorted(h["cube"].keys())
        scale = float(h.attrs.get("scale_factor", 10000))
        wl = h["wavelengths_nm"][:].astype(float)
        labels = np.stack([h["label"][d][...] for d in dates])
        first = h["cube"][dates[0]][...].astype(np.float32) / scale
        outbreak, healthy = groups(h["severity"][dates[-1]][...], labels, valid=ndvi(first, wl) >= 0.3)
        table, last = [], None
        for d in dates:
            cube = h["cube"][d][...].astype(np.float32) / scale
            for name, mask in (("healthy", healthy), ("outbreak", outbreak)):
                spec = cube[mask]
                table.append({"date": d, "group": name, "pixels": int(mask.sum()), **{k: round(v, 4) for k, v in group_means(spec, wl).items()}})
            last = cube
    rows = band_difference(last[healthy], last[outbreak], wl)
    summary = {"last_scan": dates[-1], "outbreak_pixels": int(outbreak.sum()), "healthy_pixels": int(healthy.sum()), "mean_abs_relative_difference_pct": region_summary(rows),
               "top_bands": sorted(rows, key=lambda r: r["rank"])[:10]}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("anomaly_table.csv", table), ("band_difference.csv", rows)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (out / "anomaly_summary.json").write_text(json.dumps(summary, indent=2))
    signals = signals_block(table, dates)
    if risk_index:
        p = Path(risk_index)
        idx = json.loads(p.read_text())
        if idx["dates"] != dates:
            raise ValueError(f"Dates differ: risk index has {idx['dates']}, scenes have {dates}")
        idx["signals"] = signals
        p.write_text(json.dumps(idx))
    return summary, signals


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenes", default=str(ROOT / "data" / "generated" / "scenes.h5"))
    ap.add_argument("--out-dir", default=str(ROOT / "docs"))
    ap.add_argument("--risk-index", default=None, help="a dashboard risk_index.json to add the signals block to")
    a = ap.parse_args()
    summary, signals = export(a.scenes, a.out_dir, a.risk_index)
    print(json.dumps({k: summary[k] for k in ("last_scan", "outbreak_pixels", "healthy_pixels", "mean_abs_relative_difference_pct")}, indent=2))
    print("top bands (nm):", [(r["wavelength_nm"], round(r["relative_difference_pct"], 1)) for r in summary["top_bands"][:5]])
    for k, s in signals.items():
        print(f"{s['label']:34s} healthy {s['healthy'][0]} -> {s['healthy'][-1]}   outbreak {s['outbreak'][0]} -> {s['outbreak'][-1]}")


if __name__ == "__main__":
    main()
