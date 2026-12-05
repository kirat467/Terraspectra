"""One command from the raw simulated scans to dashboard files: scene -> patches -> train -> risk maps -> spectral signals -> check.

    python data/run_pipeline.py --work /tmp/ts_run                 # everything, outputs only under /tmp/ts_run
    python data/run_pipeline.py --work /tmp/ts_run --from train    # redo from one stage onwards (earlier outputs are reused)
    python data/run_pipeline.py --work /tmp/ts_run --only check    # just validate the dashboard files already there
    python data/run_pipeline.py --dry-run                          # print the commands without running them
    python data/run_pipeline.py --publish                          # copy the finished maps to frontend/public/data/risk_cnn/

Stages, in order: scene, patches, train, maps, signals, check. Nothing outside --work is changed unless you pass --publish, so the
committed docs, models and dashboard files stay as they are. The check stage verifies the dashboard contract (dates match files,
grids match the farm, values between 0 and 1, spectral signals present) and fails loudly if not.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
STAGES = ["scene", "patches", "train", "maps", "signals", "check"]


def commands(work, farm, epochs=40, stride=3):
    """The shell command for each stage, with every output under `work`."""
    w = Path(work)
    return {
        "scene": [PY, str(ROOT / "data" / "make_scene.py"), "--farm", str(farm), "--out", str(w / "generated"), "--no-tif"],
        "patches": [PY, str(ROOT / "data" / "make_patches.py"), "--scenes", str(w / "generated" / "scenes.h5"), "--out", str(w / "generated" / "patches.npz"), "--figure", str(w / "docs" / "figures" / "pca_variance.png")],
        "train": [PY, str(ROOT / "ml" / "src" / "train_on_scenes.py"), "--patches", str(w / "generated" / "patches.npz"), "--scenes", str(w / "generated" / "scenes.h5"), "--out", str(w / "model"), "--docs", str(w / "docs"), "--epochs", str(epochs)],
        "maps": [PY, str(ROOT / "scripts" / "cnn_to_dashboard.py"), "--scenes", str(w / "generated" / "scenes.h5"), "--patches", str(w / "generated" / "patches.npz"), "--run", str(w / "model"), "--farm", str(farm), "--out", str(w / "dashboard" / "risk_cnn"), "--stride", str(stride)],
        "signals": [PY, str(ROOT / "data" / "anomaly_export.py"), "--scenes", str(w / "generated" / "scenes.h5"), "--out-dir", str(w / "docs"), "--risk-index", str(w / "dashboard" / "risk_cnn" / "risk_index.json")],
    }


def validate_outputs(risk_dir, farm_meta_path=None):
    """Return a list of problems with a folder of dashboard risk files (empty list means it is valid)."""
    d = Path(risk_dir)
    problems = []
    idx_path = d / "risk_index.json"
    if not idx_path.exists():
        return [f"{idx_path} is missing"]
    idx = json.loads(idx_path.read_text())
    dates = idx.get("dates") or []
    if not dates:
        problems.append("risk_index.json lists no dates")
    if idx.get("latest") != (dates[-1] if dates else None):
        problems.append("latest is not the last date")
    grid = None
    if farm_meta_path and Path(farm_meta_path).exists():
        grid = json.loads(Path(farm_meta_path).read_text()).get("grid")
    for date in dates:
        f = d / f"risk_{date}.json"
        if not f.exists():
            problems.append(f"{f.name} is missing")
            continue
        m = json.loads(f.read_text())
        if m.get("date") != date:
            problems.append(f"{f.name} has date {m.get('date')}")
        rows, cols = m.get("rows"), m.get("cols")
        risk = m.get("risk") or []
        if len(risk) != rows or any(len(r) != cols for r in risk):
            problems.append(f"{f.name}: risk grid is not {rows} x {cols}")
            continue
        if grid and [rows, cols] != list(grid):
            problems.append(f"{f.name}: grid {rows} x {cols} differs from the farm's {grid[0]} x {grid[1]}")
        vals = [v for r in risk for v in r if v is not None]
        if not vals:
            problems.append(f"{f.name}: no crop pixels")
        elif min(vals) < 0 or max(vals) > 1:
            problems.append(f"{f.name}: values outside 0 to 1")
        if not all(k in m for k in ("bounds", "summary", "zones", "horizon_days")):
            problems.append(f"{f.name}: missing bounds, summary, zones or horizon_days")
    sig = idx.get("signals")
    if not sig:
        problems.append("risk_index.json has no spectral signals (run the signals stage)")
    else:
        for k, s in sig.items():
            if len(s.get("healthy", [])) != len(dates) or len(s.get("outbreak", [])) != len(dates):
                problems.append(f"signal {k} does not have one value per date")
    return problems


def run_stage(name, cmd, dry):
    print(f"\n=== {name} ===\n" + " ".join(cmd), flush=True)
    if dry:
        return 0.0
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT)
    if p.returncode != 0:
        raise SystemExit(f"Stage '{name}' failed (exit code {p.returncode}). Fix it and rerun with --from {name}.")
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(ROOT / "data" / "pipeline_run"), help="folder for every output (default data/pipeline_run, git-ignore it)")
    ap.add_argument("--farm", default=str(ROOT / "frontend" / "public" / "data"), help="folder with farm_meta.json and farm_fields.geojson")
    ap.add_argument("--from", dest="start", choices=STAGES, default="scene")
    ap.add_argument("--only", choices=STAGES)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--publish", action="store_true", help="copy the finished risk maps into frontend/public/data/risk_cnn/")
    a = ap.parse_args()

    cmds = commands(a.work, a.farm, a.epochs, a.stride)
    todo = [a.only] if a.only else STAGES[STAGES.index(a.start):]
    Path(a.work).mkdir(parents=True, exist_ok=True)
    times = {}
    for st in todo:
        if st == "check":
            print("\n=== check ===", flush=True)
            problems = validate_outputs(Path(a.work) / "dashboard" / "risk_cnn", Path(a.farm) / "farm_meta.json") if not a.dry_run else []
            if problems:
                raise SystemExit("Dashboard files are not valid:\n  - " + "\n  - ".join(problems))
            print("dashboard files are valid" if not a.dry_run else "(dry run: not checked)")
        else:
            times[st] = run_stage(st, cmds[st], a.dry_run)
    if a.publish and not a.dry_run:
        target = ROOT / "frontend" / "public" / "data" / "risk_cnn"
        shutil.copytree(Path(a.work) / "dashboard" / "risk_cnn", target, dirs_exist_ok=True)
        print(f"\npublished to {target}")
    if times and not a.dry_run:
        print("\nseconds per stage:", {k: round(v, 1) for k, v in times.items()})
    print(f"\nOutputs are in {a.work}. View them: copy {a.work}/dashboard/risk_cnn to frontend/public/data/ (or rerun with --publish) and open /?risk=cnn")


if __name__ == "__main__":
    main()
