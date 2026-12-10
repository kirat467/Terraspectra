"""Integration check: raw scan cube -> API -> risk map, against the same computation done offline.

Starts the API as a separate process (the way a user or Docker would), then checks that
  1. the dates, grids and values the API serves match the files the pipeline wrote,
  2. a raw 135 x 135 x 200 scan sent to /api/predict-tile gives the same disease map as scanning it directly (stride 4), and
  3. a 300 x 300 tile (processed in blocks) gives the same map as scanning it whole.
Needs the outputs of `python data/run_pipeline.py --work WORK`.

    python scripts/integration_check.py --work /tmp/ts_run
"""
import argparse
import base64
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml" / "src"))
sys.path.insert(0, str(ROOT / "data"))
STRIDE = 4


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).astype("<u2").tobytes()).decode()


def offline_scanner(work):
    import torch
    from model_3dcnn import Crop3DCNN
    from risk_map import scan_disease_map, torch_predict_fn

    z = np.load(Path(work) / "generated" / "patches.npz")
    norm = np.load(Path(work) / "model" / "normalization.npz")
    mean, std = norm["mean"].reshape(-1), norm["std"].reshape(-1)
    model = Crop3DCNN(3)
    model.load_state_dict(torch.load(Path(work) / "model" / "model.pth", map_location="cpu"))
    disease = torch_predict_fn(model)
    predict = lambda p: disease(((p - mean[None, None, :, None, None]) / std[None, None, :, None, None]).astype(np.float32))
    return lambda cube: scan_disease_map(((cube - z["pca_mean"]) @ z["pca_components"].T).astype(np.float32), predict, patch_size=9, stride=STRIDE)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--farm", default=str(ROOT / "frontend" / "public" / "data"))
    a = ap.parse_args()
    work = Path(a.work)
    for need in ("generated/scenes.h5", "generated/patches.npz", "model/model.pth", "dashboard/risk_cnn/risk_index.json"):
        if not (work / need).exists():
            raise SystemExit(f"{work / need} is missing: run python data/run_pipeline.py --work {work} first")
    import h5py

    results = []
    check = lambda name, ok, note="": (results.append((name, bool(ok), note)), print(("PASS  " if ok else "FAIL  ") + name + (f"  ({note})" if note else ""), flush=True))
    tmp = Path(tempfile.mkdtemp())
    data = tmp / "data"
    data.mkdir()
    for f in ("farm_meta.json", "farm_fields.geojson"):
        shutil.copy(Path(a.farm) / f, data / f)
    shutil.copytree(work / "dashboard" / "risk_cnn", data / "risk_cnn")
    port = free_port()
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "TERRASPECTRA_DATA": str(data), "TERRASPECTRA_RISK": "risk_cnn", "TERRASPECTRA_MODEL": str(work / "model"),
           "TERRASPECTRA_PATCHES": str(work / "generated" / "patches.npz"), "PYTHONPATH": str(ROOT)}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(port)], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                health = call(base + "/api/health")
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise SystemExit("The API did not start:\n" + server.stdout.read().decode()[-1500:])
        check("health reports the model loaded", health["model_loaded"] and health["dates"] == 6, str(health))

        with h5py.File(work / "generated" / "scenes.h5") as h:
            dates = sorted(h["cube"].keys())
            scale = float(h.attrs.get("scale_factor", 10000))
            last = h["cube"][dates[-1]][...]
        farm = call(base + "/api/farm")
        served = call(base + "/api/dates")
        check("API dates equal the scan dates", served["dates"] == dates and served["latest"] == dates[-1])
        maps = [call(base + f"/api/risk-map?date={d}") for d in dates]
        check("every served map matches the farm grid", all([m["rows"], m["cols"]] == farm["grid"] for m in maps), f"grid {farm['grid']}")
        vals = [v for m in maps for r in m["risk"] for v in r if v is not None]
        check("served risk values lie in 0..1", min(vals) >= 0 and max(vals) <= 1, f"{len(vals)} values")
        check("served spectral signals have one value per date", all(len(s["healthy"]) == 6 for s in call(base + "/api/risk-index")["signals"].values()))

        scan = offline_scanner(work)
        tile = call(base + "/api/predict-tile", {"rows": last.shape[0], "cols": last.shape[1], "data": b64(last)})
        direct = scan(last.astype(np.float32) / scale)
        d = np.abs(np.array(tile["risk"]) - direct).max()
        check("raw scan through the API equals the direct scan", d < 2e-4, f"largest difference {d:.6f}")

        import make_large_scene as mls
        mls.generate(tmp / "big", size=300, step=5, strip=32)
        big = np.load(tmp / "big" / "large_cube_5.npy")
        t0 = time.time()
        tile = call(base + "/api/predict-tile", {"rows": 300, "cols": 300, "data": b64(big)})
        direct = scan(big.astype(np.float32) / mls.SCALE)
        d = np.abs(np.array(tile["risk"]) - direct).max()
        check("300 x 300 tile (in blocks) equals the whole scan", tile["tiled"] and d < 2e-4, f"largest difference {d:.6f}, {time.time() - t0:.1f} s")

        risk = np.array(tile["risk"])
        labels = np.load(tmp / "big" / "large_labels_5.npy")
        check("model separates stressed from healthy pixels on the new farm", risk[labels == 2].mean() > risk[labels == 0].mean() + 0.2,
              f"mean risk visible {risk[labels == 2].mean():.2f} vs healthy {risk[labels == 0].mean():.2f}")
    finally:
        server.terminate()
        shutil.rmtree(tmp, ignore_errors=True)
    bad = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(bad)} of {len(results)} checks passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
