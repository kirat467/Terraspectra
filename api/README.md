# TerraSpectra API

Serves the dashboard's farm files and risk maps over HTTP and scores a tile of a hyperspectral scan with the trained 3D-CNN.

    pip install -r api/requirements.txt
    uvicorn api.main:app --port 8000                    # from the repository root; interactive docs at http://localhost:8000/docs
    TERRASPECTRA_RISK=risk_cnn uvicorn api.main:app     # serve the trained model's maps instead of the bundled mock ones

Dashboard: `cd frontend && npm run dev`, then open `http://localhost:5173/?api=http://localhost:8000` (add `&risk=cnn` to use the model's maps when the
API serves them). The top bar says **Live API** when it worked and **Bundled data (API unreachable)** when it fell back to the files in `frontend/public/data/`.

| Endpoint | Returns |
|---|---|
| `GET /api/health` | `{"status": "ok", "version", "dates": 6, "model_loaded": true}` |
| `GET /api/dates` | `{"dates": [...], "latest": "2026-11-10"}` |
| `GET /api/farm`, `GET /api/fields`, `GET /api/risk-index` | the farm description, field boundaries (GeoJSON) and risk index |
| `GET /api/risk-map?date=2026-11-10` | one risk map; latest when `date` is left out. 404 for an unknown date (lists the valid ones), 422 for a malformed date |
| `POST /api/predict-tile` | disease probability (0..1) for every pixel of the tile you send |

## predict-tile
Body (JSON): `rows`, `cols` (9 to 512 each), `bands` (200), `dtype` (`uint16` or `float32`), `scale` (default 10000, uint16 only), `data` = base64 of the
little-endian array shaped (rows, cols, bands). Example from Python:

    import base64, numpy as np, requests
    tile = np.load("data/generated/large_cube_5.npy", mmap_mode="r")[:256, :256]
    body = {"rows": 256, "cols": 256, "data": base64.b64encode(np.ascontiguousarray(tile).astype("<u2").tobytes()).decode()}
    risk = np.array(requests.post("http://localhost:8000/api/predict-tile", json=body).json()["risk"])      # (256, 256)

Tiles larger than 256 pixels on a side are processed in blocks of 256 with a 12-pixel border (`docs/tiling.md`), so the answer equals scoring the whole tile at once.
Errors: 422 (wrong band count, wrong byte count, bad base64, NaN values, tile smaller than 9 pixels), 413 (more than 128 MB), 503 (no trained model; run
`python ml/src/train_on_scenes.py` and restart).

Measured here (CPU, 2 cores): a 256 x 256 tile takes about 0.9 s; its request is 34 MB because the 200 bands are sent raw. For a farm-sized scene send tiles one at a time.

## Limits
No login, no rate limit and CORS only for local ports: this is a development server, not a deployment. The model files are loaded once at start-up.
