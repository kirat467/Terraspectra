"""TerraSpectra API: serves the dashboard's farm files and risk maps, and scores a tile of a hyperspectral scan with the trained 3D-CNN.

    pip install -r api/requirements.txt
    uvicorn api.main:app --port 8000          # from the repository root; docs at http://localhost:8000/docs

Endpoints
    GET  /api/health                      status, number of dates, whether the model is loaded
    GET  /api/dates                       {"dates": [...], "latest": "..."}
    GET  /api/farm                        farm_meta.json
    GET  /api/fields                      farm_fields.geojson
    GET  /api/risk-index                  risk_index.json (history and spectral signals)
    GET  /api/risk-map?date=YYYY-MM-DD    one risk map (latest when date is left out)
    POST /api/predict-tile                disease probability for every pixel of a tile you send (JSON with base64 data, see TileRequest)

Environment variables: TERRASPECTRA_DATA (folder with farm_meta.json, default frontend/public/data), TERRASPECTRA_RISK (sub-folder with the risk files,
default "risk"; use "risk_cnn" for the trained model's maps), TERRASPECTRA_MODEL (default ml/models/cnn_run), TERRASPECTRA_PATCHES (PCA file, default
data/generated/patches.npz).
"""
import base64
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "ml" / "src"))

VERSION = "0.1.0"
BANDS = 200
MAX_TILE_SIDE = 512            # pixels per side in one request
MAX_BYTES = 128 * 1024 * 1024  # decoded size of one request
TILE, HALO, STRIDE = 256, 12, 4  # tiling rule from docs/tiling.md: halo = 8 + (stride - 1) + 1, multiples of the stride
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class TileRequest(BaseModel):
    rows: int = Field(..., ge=9, le=MAX_TILE_SIDE, description="tile height in pixels (at least 9: one patch)")
    cols: int = Field(..., ge=9, le=MAX_TILE_SIDE, description="tile width in pixels")
    bands: int = Field(BANDS, description="number of spectral bands; the model expects 200")
    dtype: str = Field("uint16", pattern="^(uint16|float32)$")
    scale: float = Field(10000.0, gt=0, description="divide uint16 values by this to get reflectance 0..1 (ignored for float32)")
    data: str = Field(..., description="base64 of the little-endian array with shape (rows, cols, bands), row-major")


def default_scan_fn():
    """Build the real scanner (PCA + trained 3D-CNN + sliding window) or return None when the files are missing."""
    model_dir = Path(os.environ.get("TERRASPECTRA_MODEL", ROOT / "ml" / "models" / "cnn_run"))
    patches = Path(os.environ.get("TERRASPECTRA_PATCHES", ROOT / "data" / "generated" / "patches.npz"))
    if not (model_dir / "model.pth").exists() or not (model_dir / "normalization.npz").exists() or not patches.exists():
        return None
    import torch
    from model_3dcnn import Crop3DCNN
    from risk_map import scan_disease_map, torch_predict_fn

    z = np.load(patches)
    norm = np.load(model_dir / "normalization.npz")
    mean, std = norm["mean"].reshape(-1), norm["std"].reshape(-1)
    model = Crop3DCNN(num_classes=3)
    model.load_state_dict(torch.load(model_dir / "model.pth", map_location="cpu"))
    disease = torch_predict_fn(model)
    predict = lambda p: disease(((p - mean[None, None, :, None, None]) / std[None, None, :, None, None]).astype(np.float32))
    pca_mean, comps = z["pca_mean"], z["pca_components"]

    def scan(block):                      # (rows, cols, 200) reflectance 0..1 -> (rows, cols) disease probability
        reduced = ((block.astype(np.float32) - pca_mean) @ comps.T).astype(np.float32)
        return scan_disease_map(reduced, predict, patch_size=9, stride=STRIDE)

    return scan


def create_app(data_dir=None, risk_dir=None, scan_fn="auto"):
    """scan_fn: a function (rows, cols, bands) reflectance -> (rows, cols) probabilities; "auto" loads the trained model if its files exist; None disables the endpoint."""
    data = Path(data_dir or os.environ.get("TERRASPECTRA_DATA", ROOT / "frontend" / "public" / "data"))
    risk = data / (risk_dir or os.environ.get("TERRASPECTRA_RISK", "risk"))
    state = {"scan": default_scan_fn() if scan_fn == "auto" else scan_fn}

    app = FastAPI(title="TerraSpectra API", version=VERSION)
    # the dashboard's dev and preview servers, on any local port
    app.add_middleware(CORSMiddleware, allow_origin_regex=r"^http://(localhost|127\.0\.0\.1)(:\d+)?$", allow_methods=["GET", "POST"], allow_headers=["*"])

    def read_json(path, what):
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"{what} not found ({path.name}); generate it first (see docs/run_instructions.md)")
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            raise HTTPException(status_code=500, detail=f"{what} is not valid JSON ({path.name})")

    def index():
        return read_json(risk / "risk_index.json", "Risk index")

    @app.get("/api/health")
    def health():
        dates = index()["dates"] if (risk / "risk_index.json").exists() else []
        return {"status": "ok", "version": VERSION, "dates": len(dates), "model_loaded": state["scan"] is not None}

    @app.get("/api/dates")
    def dates():
        idx = index()
        return {"dates": idx["dates"], "latest": idx.get("latest", idx["dates"][-1])}

    @app.get("/api/farm")
    def farm():
        return read_json(data / "farm_meta.json", "Farm description")

    @app.get("/api/fields")
    def fields():
        return read_json(data / "farm_fields.geojson", "Field boundaries")

    @app.get("/api/risk-index")
    def risk_index():
        return index()

    @app.get("/api/risk-map")
    def risk_map(date: str | None = Query(None, description="YYYY-MM-DD; latest when omitted")):
        idx = index()
        if date is None:
            date = idx.get("latest", idx["dates"][-1])
        if not DATE.match(date):
            raise HTTPException(status_code=422, detail="date must look like 2026-11-10")
        if date not in idx["dates"]:
            raise HTTPException(status_code=404, detail=f"No scan for {date}. Available: {', '.join(idx['dates'])}")
        return read_json(risk / f"risk_{date}.json", "Risk map")

    @app.post("/api/predict-tile")
    def predict_tile(req: TileRequest):
        if state["scan"] is None:
            raise HTTPException(status_code=503, detail="No trained model is loaded. Train one (python ml/src/train_on_scenes.py) and restart the server.")
        if req.bands != BANDS:
            raise HTTPException(status_code=422, detail=f"The model expects {BANDS} bands, got {req.bands}")
        item = 2 if req.dtype == "uint16" else 4
        need = req.rows * req.cols * req.bands * item
        if need > MAX_BYTES:
            raise HTTPException(status_code=413, detail="Tile is too large; send at most 512 x 512 pixels")
        try:
            raw = base64.b64decode(req.data, validate=True)
        except Exception:
            raise HTTPException(status_code=422, detail="data is not valid base64")
        if len(raw) != need:
            raise HTTPException(status_code=422, detail=f"data has {len(raw)} bytes but rows x cols x bands x {item} = {need}")
        arr = np.frombuffer(raw, dtype="<u2" if req.dtype == "uint16" else "<f4").reshape(req.rows, req.cols, req.bands)
        cube = arr.astype(np.float32) / (req.scale if req.dtype == "uint16" else 1.0)
        if not np.isfinite(cube).all():
            raise HTTPException(status_code=422, detail="data contains NaN or infinite values")
        if req.rows > TILE or req.cols > TILE:
            import tiling
            out = tiling.process_tiled(lambda r0, r1, c0, c1: cube[r0:r1, c0:c1], (req.rows, req.cols), state["scan"], tile=TILE, halo=HALO)
        else:
            out = state["scan"](cube)
        out = np.clip(np.asarray(out, dtype=np.float64), 0.0, 1.0)
        return {"rows": req.rows, "cols": req.cols, "risk": np.round(out, 4).tolist(), "tiled": bool(req.rows > TILE or req.cols > TILE)}

    return app


app = create_app()
