"""Benchmark tiling on a large scene: time, peak memory and agreement with processing the whole scene at once.

The function is the real one: the trained 3D-CNN scanned over 9 x 9 x 20 windows (ml/src/risk_map.scan_disease_map, stride 4) after the PCA
reduction fitted on a sample of rows. Every setting runs in a fresh Python process (so peak memory is clean) and its map is saved, then
compared with the whole-scene map.

    python data/tiling_benchmark.py --cube data/generated/large_cube_5.npy --patches data/generated/patches.npz --out docs/tiling_benchmark.json
"""
import argparse
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "ml" / "src"))
SCALE = 10000.0
STRIDE = 4
HALO = 12                      # 8 (a 9 x 9 window reaches 8 pixels) + 3 (stride 4 can add one extra edge window); a multiple of the stride


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def make_fn(patches, model_dir):
    import torch
    from model_3dcnn import Crop3DCNN
    from risk_map import scan_disease_map, torch_predict_fn

    z = np.load(patches)
    norm = np.load(Path(model_dir) / "normalization.npz")
    mean, std = norm["mean"].reshape(-1), norm["std"].reshape(-1)
    model = Crop3DCNN(num_classes=3)
    model.load_state_dict(torch.load(Path(model_dir) / "model.pth", map_location="cpu"))
    disease = torch_predict_fn(model)
    predict = lambda p: disease(((p - mean[None, None, :, None, None]) / std[None, None, :, None, None]).astype(np.float32))
    pca_mean, comps = z["pca_mean"], z["pca_components"]

    def fn(block):                                              # (rows, cols, 200) uint16 -> (rows, cols) disease probability
        reduced = (((block.astype(np.float32) / SCALE) - pca_mean) @ comps.T).astype(np.float32)
        return scan_disease_map(reduced, predict, patch_size=9, stride=STRIDE)

    return fn


def worker(a):
    import tiling

    cube = np.load(a.cube, mmap_mode="r")
    fn = make_fn(a.patches, a.model)
    t0 = time.time()
    if a.tile == 0:
        out = fn(np.asarray(cube))
    else:
        out = tiling.process_tiled(lambda r0, r1, c0, c1: np.asarray(cube[r0:r1, c0:c1]), cube.shape[:2], fn, tile=a.tile, halo=HALO)
    np.save(a.save, out.astype(np.float32))
    print(json.dumps({"seconds": round(time.time() - t0, 1), "peak_mb": round(peak_mb(), 0)}))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cube", default=str(ROOT / "data" / "generated" / "large_cube_5.npy"))
    ap.add_argument("--patches", default=str(ROOT / "data" / "generated" / "patches.npz"))
    ap.add_argument("--model", default=str(ROOT / "ml" / "models" / "cnn_run"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "tiling_benchmark.json"))
    ap.add_argument("--tiles", default="128,256,512")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--tile", type=int, default=0)
    ap.add_argument("--save")
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    shape = list(np.load(a.cube, mmap_mode="r").shape)
    results, maps = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for tile in [0] + [int(t) for t in a.tiles.split(",")]:
            save = str(Path(tmp) / f"map_{tile}.npy")
            cmd = [sys.executable, "-I", __file__, "--worker", "--cube", a.cube, "--patches", a.patches, "--model", a.model, "--tile", str(tile), "--save", save]
            r = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
            maps[tile] = np.load(save)
            r["tile"] = tile or "whole scene"
            results.append(r)
        for r in results:
            t = 0 if r["tile"] == "whole scene" else r["tile"]
            r["max_abs_difference_from_whole_scene"] = float(np.abs(maps[t] - maps[0]).max())
    info = {"cube_shape": shape, "stride": STRIDE, "halo": HALO, "results": results}
    Path(a.out).write_text(json.dumps(info, indent=2))
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
