"""Step 11 - Word project report and PowerPoint section built from the real results of the earlier steps.

The forecasting appendix and the forecasting slides are added automatically when steps 9-10 have been run.
"""
import os
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches as PI
from pptx.util import Pt as PPt

from src.utils import make_dirs, read_json

# ===================== SETTINGS =====================
AUTHOR = "Kailash Kumar"
ORG = "Infotact Solutions"
PROJECT = "TerraSpectra: Hyperspectral Crop Disease Forecasting"
# ====================================================

make_dirs("reports")
REPORT, PPTX = "reports/TerraSpectra_Project_Report.docx", "reports/TerraSpectra_DataPrep_Section.pptx"


def csv_or_none(p):
    return pd.read_csv(p) if os.path.exists(p) else None


def md_bullets(path, title):
    if not os.path.exists(path):
        return []
    txt = open(path, encoding="utf-8").read()
    if title not in txt:
        return []
    return [line[2:].strip() for line in txt.split(title, 1)[1].split("\n## ", 1)[0].splitlines() if line.startswith("- ")]


scene, quality = read_json("data/metadata/scene_metadata.json"), read_json("data/metadata/quality_report.json")
smooth, dsm = read_json("data/metadata/smoothing_choice.json"), read_json("data/metadata/dataset_metadata.json")
cw, leak = read_json("data/processed/class_weights.json"), read_json("data/metadata/leakage_demo.json")
summ = read_json("data/metadata/timeseries_summary.json")
base, fisher = csv_or_none("data/metadata/baseline_results.csv"), csv_or_none("data/metadata/indices_fisher_scores.csv")
dist, lstats = csv_or_none("data/metadata/class_distribution_patches.csv"), csv_or_none("data/metadata/label_stats.csv")
top_b, smooth_cmp = csv_or_none("data/metadata/top_bands.csv"), csv_or_none("data/metadata/smoothing_comparison.csv")
fres, fcv = csv_or_none("data/metadata/forecast_results.csv"), csv_or_none("data/metadata/forecast_cv.csv")
fimp = csv_or_none("data/metadata/forecast_feature_importance.csv")
verdict = md_bullets("docs/forecast_baselines.md", "## Verdict")
cls_lines = md_bullets("docs/forecast_baselines.md", "## Classification (stress proxy)")
dataset_name = scene.get("dataset", "unknown")
is_test = "Indian" in dataset_name
n_p, idx_names, classes = dsm.get("n_patches", {}), dsm.get("indices", []), dsm.get("classes", {})
has_fc = fres is not None and bool(summ)

# =================== WORD REPORT ===================
doc = Document()
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(11)


def table(df, max_rows=25):
    if df is None or len(df) == 0:
        return
    df = df.head(max_rows)
    t = doc.add_table(rows=1, cols=len(df.columns))
    try:
        t.style = "Light Grid Accent 1"
    except Exception:
        t.style = "Table Grid"
    for i, c in enumerate(df.columns):
        t.rows[0].cells[i].text = str(c)
    for _, r in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(r.values):
            cells[i].text = f"{v:.4g}" if isinstance(v, float) else str(v)
    doc.add_paragraph()


def fig(name, caption, width=6.0):
    p = f"reports/figures/{name}.png"
    if os.path.exists(p):
        doc.add_picture(p, width=Inches(width))
        doc.add_paragraph(caption).runs[0].italic = True


def bullets(items):
    for x in items:
        doc.add_paragraph(str(x), style="List Bullet")


doc.add_heading(PROJECT, 0)
doc.add_paragraph(f"Project report: data collection and preparation\n{AUTHOR} | {ORG} | {date.today()}")
doc.add_heading("1. Objective", 1)
doc.add_paragraph("Build a clean, reproducible and leakage-free hyperspectral dataset (patches, labels, vegetation indices and weather "
                  "features) that the modeling team can use for crop disease detection and forecasting.")
doc.add_heading("2. Data", 1)
bullets([f"Dataset used: {dataset_name}", f"Scene shape (bands, H, W): {scene.get('shape_BHW')}",
         f"Wavelength range: {scene.get('wavelength_min_nm')} - {scene.get('wavelength_max_nm')} nm",
         "Weather: NASA POWER daily data (temperature, humidity, rainfall, radiation)"])
if is_test:
    doc.add_paragraph("Note: the pipeline was developed and validated on the Indian Pines benchmark (crop-type classes, not disease labels) while "
                      "real disease labels were being arranged. All steps are config-driven and can be re-run on a real scene.")
doc.add_heading("3. Cleaning and quality", 1)
table(pd.DataFrame({"item": list(quality.keys()), "value": list(quality.values())}))
doc.add_paragraph("Steps: reflectance scaling, water-absorption band removal, noisy-band detection, cloud/shadow masking, spectral gap filling, clipping to [0, 1].")
fig("d7_bad_band_removal", "Figure 1: Band removal")
fig("d8_spectra_check", "Figure 2: Spectra after cleaning")
doc.add_heading("4. Reprojection and label alignment", 1)
doc.add_paragraph("Imagery was resampled bilinearly and labels with nearest-neighbour, so class values are never interpolated. Alignment was checked by overlay.")
fig("d9_alignment_check", "Figure 3: Label alignment check")
table(lstats)
doc.add_heading("5. Smoothing, normalization and features", 1)
bullets([f"Savitzky-Golay smoothing: window {smooth.get('savgol_window')}, polynomial order {smooth.get('savgol_polyorder')}",
         "Normalization: per-band z-score with training-patch statistics only (prevents leakage)", f"Vegetation indices: {idx_names}",
         "Weather risk features: rolling temperature, humidity, rainfall, favourable-day counts (generic fungal-risk proxy)"])
fig("d12_smoothing", "Figure 4: Spectral smoothing")
fig("d13_index_maps", "Figure 5: Vegetation index maps")
table(fisher)
doc.add_heading("6. Dataset preparation", 1)
bullets([f"Patch size {dsm.get('patch_size')}x{dsm.get('patch_size')}, non-overlapping",
         f"Spatial block split (blocks of {dsm.get('block_size_patches')}x{dsm.get('block_size_patches')} patches, seed {dsm.get('split_seed')}); random pixel split avoided",
         f"Patches: train {n_p.get('train')}, validation {n_p.get('val')}, test {n_p.get('test')}",
         f"Classes: {len(classes)}; training imbalance ratio {cw.get('imbalance_ratio_train', 'NA')}",
         "Imbalance handling: balanced class weights and an oversampling index (no data duplicated on disk)"])
fig("d17_spatial_split", "Figure 6: Spatial split map")
fig("d18_class_distribution_splits", "Figure 7: Class distribution per split")
table(dist)
doc.add_heading("7. Dataset validation with baseline models", 1)
doc.add_paragraph("Simple baselines were trained only to confirm that the dataset carries learnable signal; they are not the project's final model.")
table(base)
if leak:
    doc.add_paragraph(f"Leakage check: random-split accuracy {leak['random_split']['accuracy']:.3f} vs spatial-split accuracy {leak['spatial_split']['accuracy']:.3f}.")
fig("d23_leakage_demo", "Figure 8: Random vs spatial split")
fig("d23_band_importance", "Figure 9: Important spectral regions")
table(top_b)
doc.add_heading("8. Limitations and risks", 1)
lim = (["Results are on a benchmark dataset; real disease labels are the main pending dependency."] if is_test else []) + [
    "Cloud/shadow masking is heuristic unless the official sensor mask is used.",
    "Weather thresholds are a generic proxy and need disease-specific values from a domain expert.",
    "Small test sets give wide confidence intervals; scores must be read together with n_test."]
if cw.get("rare_classes_lt5_train"):
    lim.append(f"Classes with fewer than 5 training patches: {cw['rare_classes_lt5_train']}.")
bullets(lim)
doc.add_heading("9. Reproduction and handover", 1)
bullets(["pip install -r requirements.txt", "python scripts/run_all.py (fixed seeds; see README)",
         "Dataset: data/processed/terraspectra_dataset.h5 | loaders: handover/", "Demo: streamlit run scripts/demo_app.py"])
doc.add_heading("10. Conclusion", 1)
doc.add_paragraph("A documented, scripted and leakage-aware data preparation pipeline is in place. The dataset is ready for the modeling team, and "
                  "the same scripts can process a real hyperspectral scene once disease labels are available.")

if has_fc:
    doc.add_heading("Appendix A: Forecasting data and baselines", 1)
    doc.add_paragraph("A time series of vegetation greenness (NDVI) and weather was built to support the forecasting part, and simple baselines were evaluated.")
    doc.add_heading("A.1 Data", 2)
    bullets([f"Sentinel-2 L2A (Microsoft Planetary Computer); {summ.get('scenes_used')} dates in {summ.get('date_range')}",
             "Cloud, shadow, snow and water pixels removed with the scene classification layer (SCL); NDVI from bands B04 and B08",
             f"{summ.get('observations')} cell-date observations on a grid of cells over the study area",
             f"Forecasting table: {summ.get('table_rows')} rows; temporal split {summ.get('split_counts')}",
             "Weather: NASA POWER rolling features that look backwards only (no future information)",
             f"Targets: NDVI change at the next observation (regression) and NDVI drop larger than {summ.get('drop_threshold')} (classification). "
             "These are stress proxies, NOT disease labels."])
    doc.add_heading("A.2 Evaluation protocol", 2)
    bullets(["Temporal split: train = earliest dates, test = latest dates", "Training rows whose target looked into the evaluation period were purged",
             "Best model chosen on validation error, not test error",
             "Confidence intervals by bootstrapping dates (cells are spatially correlated, so dates are the independent units)"])
    doc.add_heading("A.3 Results", 2)
    table(fres[[c for c in ["model", "uses_weather", "val_mae", "test_mae", "test_r2", "test_skill_vs_persistence"] if c in fres.columns]].round(4))
    bullets(verdict)
    fig("d27_model_comparison", "Figure A1: Test MAE of the baselines")
    fig("d27_predictions", "Figure A2: Predictions on the test period")
    fig("d26_ndvi_timeseries", "Figure A3: NDVI time series per grid cell with rainfall")
    fig("d26_ndvi_heatmap", "Figure A4: NDVI by cell and date")
    if fcv is not None:
        doc.add_heading("A.4 Expanding-window cross-validation (MAE)", 2)
        table(fcv.round(4))
    if fimp is not None:
        doc.add_heading("A.5 Feature importance (descriptive)", 2)
        table(fimp.round(4), 10)
    if cls_lines:
        doc.add_heading("A.6 Stress-proxy classification", 2)
        bullets(cls_lines)
    doc.add_heading("A.7 Limitations", 2)
    bullets(["Few dates and one small area: uncertainty is wide; persistence ('no change') is a strong baseline for smooth NDVI series.",
             "NDVI change can also come from harvest, irrigation or drought, not only disease.",
             "A true disease-forecasting claim needs confirmed disease labels from the field."])
doc.save(REPORT)
print("Saved", REPORT)

# =================== POWERPOINT ===================
NAVY, GREY = RGBColor(0x1B, 0x2A, 0x5C), RGBColor(0x44, 0x44, 0x44)
prs = Presentation()
prs.slide_width, prs.slide_height = PI(13.333), PI(7.5)
blank = prs.slide_layouts[6]


def add_text(s, text, x, y, w, h, size=18, bold=False, color=GREY):
    tf = s.shapes.add_textbox(PI(x), PI(y), PI(w), PI(h)).text_frame
    tf.word_wrap = True
    for k, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.text = line
        p.font.size, p.font.bold, p.font.color.rgb = PPt(size), bold, color
        p.space_after = PPt(6)


def add_fig(s, name, x, y, w):
    p = f"reports/figures/{name}.png"
    if os.path.exists(p):
        s.shapes.add_picture(p, PI(x), PI(y), width=PI(w))


def new_slide(title):
    s = prs.slides.add_slide(blank)
    add_text(s, title, 0.6, 0.35, 12, 0.9, size=30, bold=True, color=NAVY)
    return s


s = prs.slides.add_slide(blank)
add_text(s, PROJECT, 0.8, 2.2, 11.5, 1.5, size=38, bold=True, color=NAVY)
add_text(s, f"Data Collection & Preparation\n{AUTHOR} | {ORG}", 0.8, 4.0, 11, 1.5, size=22)
s = new_slide("1. Data sources and approach")
n_bands = scene.get("shape_BHW", ["?"])[0] if scene.get("shape_BHW") else "?"
add_text(s, f"Data used: {dataset_name}\nCandidate hyperspectral sensors: EMIT, EnMAP, PRISMA, DESIS, Hyperion\n"
            f"Weather: NASA POWER (temperature, humidity, rainfall, radiation)\nHyperspectral advantage: {n_bands} narrow bands show stress early\n"
            "Tools: Python, Rasterio, GDAL, NumPy, SciPy, HDF5", 0.6, 1.5, 12, 4.5, size=20)
s = new_slide("2. Cleaning and preprocessing pipeline")
add_text(s, "Scaling > water/noisy band removal > cloud/shadow mask > gap filling > reprojection (labels: nearest) > "
            "Savitzky-Golay smoothing > indices > patches > spatial split > train-only z-score", 0.6, 1.3, 12, 1.3, size=16)
add_text(s, f"Bands: {quality.get('bands_original')} -> {quality.get('bands_after_cleaning')}\nFinal NaN: {quality.get('nan_percent_final')}%\n"
            f"Smoothing: window {smooth.get('savgol_window')}, order {smooth.get('savgol_polyorder')}", 0.6, 2.9, 4.2, 3, size=18)
add_fig(s, "d12_smoothing", 5.0, 2.8, 8.0)
s = new_slide("3. Final dataset")
add_text(s, f"Patch {dsm.get('patch_size')}x{dsm.get('patch_size')}, {dsm.get('bands')} bands + {len(idx_names)} indices\n"
            f"Train {n_p.get('train')} | Val {n_p.get('val')} | Test {n_p.get('test')}\n"
            f"Classes: {len(classes)} | imbalance ratio {cw.get('imbalance_ratio_train', 'NA')}x\nSpatial block split, train-only normalization",
         0.6, 1.4, 5.2, 4.5, size=18)
add_fig(s, "d17_spatial_split", 6.0, 1.4, 7.0)
add_fig(s, "d18_class_distribution_splits", 6.0, 4.6, 5.0)
s = new_slide("4. Challenges and learnings")
add_text(s, "\n".join(["- Hyperspectral files are huge: start with subsets and script every step",
                       "- Random pixel splits leak information: spatial blocks were used instead",
                       "- Normalization statistics must come from the training data only",
                       "- Labels are resampled with nearest neighbour, never bilinear",
                       "- Disease labels are the critical dependency for real results"] +
                      (["- Pipeline validated on a benchmark; next: real scene and disease labels"] if is_test else [])), 0.6, 1.5, 12, 5, size=22)
if has_fc:
    s = new_slide("5. Forecasting data: NDVI time series and weather")
    add_text(s, f"Sentinel-2 NDVI, {summ.get('scenes_used')} clear dates\nCloud/shadow removed with SCL\nWeather: NASA POWER rolling features (backward-looking)\n"
                f"Table: {summ.get('table_rows')} rows, temporal split\nTarget = next NDVI change (stress proxy)", 0.6, 1.5, 4.8, 4.5, 18)
    add_fig(s, "d26_ndvi_timeseries", 5.6, 1.6, 7.3)
    s = new_slide("6. Forecasting baselines: honest findings")
    add_text(s, "\n".join(["- " + v for v in verdict[:3]] + ["- Targets are proxies; disease labels are still needed"]), 0.6, 1.5, 5.4, 5, 16)
    add_fig(s, "d27_model_comparison", 6.2, 1.6, 6.8)
prs.save(PPTX)
print("Saved", PPTX)
print("Step 11 done.")
