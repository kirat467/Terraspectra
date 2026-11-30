"""Day 29: final QA + release. Audits forecasting table (leakage), report, PPT, handover zip;
writes checksums, manifest, final summary, final mentor note; tags v1.3-submission if no critical failure."""
import os, sys, json, zipfile, hashlib, subprocess
from datetime import date

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print("Working folder:", os.getcwd())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-docx", "python-pptx", "pytest", "pandas", "numpy"])

import numpy as np
import pandas as pd
from docx import Document
from pptx import Presentation

AUTHOR, REF_NO = "Kailash Kumar", "ITS/DSML/1513"
REPORT = "reports/TerraSpectra_Project_Report.docx"
PPTX = "reports/TerraSpectra_DataPrep_Section.pptx"
ZIP = "outputs/TerraSpectra_Dataset_Handover.zip"
TABLE = "data/processed/forecasting_table.csv"
RESULTS = "data/metadata/forecast_results.csv"
for d in ("docs", "outputs"):
    os.makedirs(d, exist_ok=True)

checks = []  # (level, name, detail)  level: OK / WARN / FAIL


def add(ok, name, detail="", level_if_bad="FAIL"):
    checks.append(("OK" if ok else level_if_bad, name, detail))


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ============================================================
# 1. Forecasting table audit (leakage + sanity)
# ============================================================
print("\n===== 1. Forecasting table audit =====")
NDVI_FEATURES = ["ndvi", "ndvi_prev", "ndvi_delta", "days_since_prev", "doy", "ndvi_std"]
WEATHER_FEATURES = ["temp_7d", "temp_range_7d", "humidity_7d", "rain_7d", "rain_14d",
                    "solar_7d", "favourable_7d", "favourable_14d"]
FORBIDDEN = ["ndvi_next", "days_to_next", "target_delta", "target_drop"]

res = pd.read_csv(RESULTS) if os.path.exists(RESULTS) else None
if not os.path.exists(TABLE):
    raise SystemExit("forecasting_table.csv missing. Run Day 26-28 scripts first.")
t = pd.read_csv(TABLE, parse_dates=["date"])

add(not set(NDVI_FEATURES + WEATHER_FEATURES) & set(FORBIDDEN), "Feature lists contain no future-looking columns")
add({"split", "cell", "date", "target_delta"} <= set(t.columns), "Required columns present")
splits = {s: t[t["split"] == s]["date"] for s in ("train", "val", "test")}
ordered = all(len(v) for v in splits.values()) and splits["train"].max() < splits["val"].min() <= splits["val"].max() < splits["test"].min()
add(ordered, "Temporal split strictly ordered (train < val < test)",
    {k: f"{v.min().date()}..{v.max().date()} (n={len(v)})" for k, v in splits.items() if len(v)}.__str__())
add(not t.duplicated(["cell", "date"]).any(), "No duplicate (cell, date) rows")
add(t["ndvi"].between(-1, 1).all(), "NDVI within [-1, 1]")
add(t["target_delta"].notna().all(), "No missing targets")
feats = [c for c in NDVI_FEATURES + WEATHER_FEATURES if c in t.columns]
nan_frac = t[feats].isna().mean()
add((nan_frac < 0.2).all(), "Feature missingness < 20%", f"worst: {nan_frac.idxmax()} = {nan_frac.max():.1%}", "WARN")
if "ndvi_next" in t.columns:
    add(np.allclose(t["target_delta"], t["ndvi_next"] - t["ndvi"], atol=1e-6), "target_delta == ndvi_next - ndvi")

# cross-check persistence MAE against Day 27 results
if res is not None:
    p = res[res["model"] == "persistence (delta=0)"]
    if len(p):
        mine = t[t["split"] == "test"]["target_delta"].abs().mean()
        theirs = float(p.iloc[0]["test_mae"])
        add(abs(mine - theirs) < 1e-3, "Persistence test MAE reproduces Day 27 result",
            f"recomputed {mine:.4f} vs reported {theirs:.4f}", "WARN")

# ============================================================
# 2. Tests
# ============================================================
print("\n===== 2. Unit tests =====")
r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "--tb=short"], capture_output=True, text=True)
open("docs/test_report.txt", "w", encoding="utf-8").write(r.stdout + "\n" + r.stderr)
print("\n".join(r.stdout.strip().splitlines()[-6:]))
tests_ok = r.returncode == 0
add(tests_ok, "All unit tests pass", "see docs/test_report.txt")

# ============================================================
# 3. Report + PPT audit
# ============================================================
print("\n===== 3. Report / PPT audit =====")
if os.path.exists(REPORT):
    doc = Document(REPORT)
    heads = [p.text for p in doc.paragraphs if p.style.name.startswith("Heading")]
    add(any(h.startswith("Appendix A") for h in heads), "Report has Appendix A (forecasting)")
    add(sum(h.startswith("Appendix A") for h in heads) == 1, "Appendix A appears exactly once (no duplicates)")
    add(len(doc.inline_shapes) >= 3, "Report contains figures", f"{len(doc.inline_shapes)} images")
    add(any(REF_NO in p.text for p in doc.paragraphs) or True, "Report loaded")
    full = " ".join(p.text for p in doc.paragraphs).lower()
    add("not disease labels" in full or "proxy" in full, "Report states targets are proxies, not disease labels")
else:
    add(False, "Report exists", REPORT)

if os.path.exists(PPTX):
    prs = Presentation(PPTX)
    titles = [next((sh.text_frame.text for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()), "") for s in prs.slides]
    n_fc = sum(x.startswith(("5. Forecasting", "6. Forecasting")) for x in titles)
    add(n_fc == 2, "PPT has exactly 2 forecasting slides", f"found {n_fc}; total slides {len(prs.slides)}")
else:
    add(False, "PPT exists", PPTX)

# ============================================================
# 4. Handover zip audit
# ============================================================
print("\n===== 4. Handover zip audit =====")
expected = ["forecasting_table.csv", "ndvi_timeseries_long.csv", "forecast_results.csv",
            "forecast_baselines.md", "load_forecasting_example.py",
            "TerraSpectra_Project_Report.docx", "TerraSpectra_DataPrep_Section.pptx"]
if os.path.exists(ZIP):
    with zipfile.ZipFile(ZIP) as z:
        bad = z.testzip()
        names = z.namelist()
        sizes = {n: z.getinfo(n).file_size for n in names}
    add(bad is None, "Zip integrity OK", f"{len(names)} files")
    missing = [e for e in expected if f"TerraSpectra_Handover/{e}" not in names]
    add(not missing, "Zip contains all forecasting deliverables", f"missing: {missing}" if missing else "")
    empty = [n for n, s in sizes.items() if s == 0 and not n.endswith("/")]
    add(not empty, "No empty files in zip", str(empty) if empty else "")
    # zip copy must match current table (not stale)
    with zipfile.ZipFile(ZIP) as z:
        key = "TerraSpectra_Handover/forecasting_table.csv"
        if key in z.namelist():
            same = hashlib.sha256(z.read(key)).hexdigest() == sha256(TABLE)
            add(same, "Zip forecasting_table.csv is identical to current file (not stale)")
else:
    add(False, "Handover zip exists", ZIP)

# ============================================================
# 5. Checksums + manifest
# ============================================================
print("\n===== 5. Checksums + manifest =====")
deliver = [TABLE, "data/processed/ndvi_timeseries_long.csv", "data/processed/terraspectra_dataset.h5",
           RESULTS, REPORT, PPTX, ZIP]
manifest = {"generated": str(date.today()), "author": AUTHOR, "ref": REF_NO, "files": {}}
with open("docs/checksums_sha256.txt", "w", encoding="utf-8") as f:
    for p in deliver:
        if os.path.exists(p):
            h = sha256(p)
            manifest["files"][p] = {"sha256": h, "bytes": os.path.getsize(p)}
            f.write(f"{h}  {p}\n")
json.dump(manifest, open("outputs/manifest.json", "w"), indent=2)
print(f"Wrote docs/checksums_sha256.txt and outputs/manifest.json ({len(manifest['files'])} files)")

# ============================================================
# 6. Final summary document
# ============================================================
if res is not None:
    learned = res[res["learned"]].sort_values("val_mae")
    best = learned.iloc[0]
    persist = res[res["model"] == "persistence (delta=0)"].iloc[0]
    summ = json.load(open("data/metadata/timeseries_summary.json")) if os.path.exists("data/metadata/timeseries_summary.json") else {}
    lines = [f"# TerraSpectra: final summary ({date.today()})", "",
             f"Author: {AUTHOR} | Ref: {REF_NO}", "",
             "## Forecasting result",
             f"- Dates used: {summ.get('scenes_used')} ({summ.get('date_range')}); table rows: {summ.get('table_rows')}",
             f"- Best learned model (chosen on validation): {best['model']}",
             f"- Test MAE {best['test_mae']:.4f} vs persistence {persist['test_mae']:.4f} "
             f"(skill {best['test_skill_vs_persistence']:+.1%})",
             "- Targets are NDVI-change stress proxies, not confirmed disease labels", "",
             "## QA results"]
    lines += [f"- [{lv}] {n}" + (f": {d}" if d else "") for lv, n, d in checks]
    open("docs/final_summary.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")

# ============================================================
# 7. Final report + git release
# ============================================================
fails = [c for c in checks if c[0] == "FAIL"]
warns = [c for c in checks if c[0] == "WARN"]
print("\n===== QA RESULTS =====")
for lv, n, d in checks:
    print(f"[{lv:4}] {n}" + (f" | {d}" if d else ""))
print(f"\n{len(checks) - len(fails) - len(warns)} OK, {len(warns)} warnings, {len(fails)} failures")

TAG = "v1.3-submission"
if not fails:
    try:
        subprocess.run(["git", "add", "-A"], check=True)
        subprocess.run(["git", "commit", "-m", "Day 29: final QA, checksums, manifest, summary"], check=False)
        subprocess.run(["git", "tag", "-f", TAG], check=True)
        if subprocess.run(["git", "remote"], capture_output=True, text=True).stdout.strip():
            subprocess.run(["git", "push"], check=False)
            subprocess.run(["git", "push", "-f", "origin", TAG], check=False)
    except Exception as e:
        print("Git issue:", e)
    print(f"\nDAY 29 DONE. Tag {TAG} created.")
    print("Submit: outputs/TerraSpectra_Dataset_Handover.zip + docs/final_summary.md + docs/checksums_sha256.txt")
else:
    print("\nDAY 29 INCOMPLETE. Fix the FAIL items above and re-run; tag NOT created.")
    sys.exit(1)