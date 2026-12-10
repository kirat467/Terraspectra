# Running the API in Docker

    docker compose up --build          # API on http://localhost:8000 (docs at /docs)
    TERRASPECTRA_RISK=risk_cnn docker compose up    # serve the trained model's maps (needs frontend/public/data/risk_cnn in the image: rebuild after adding it)

The image holds only code and the small dashboard files. The trained model (`ml/models/cnn_run/`) and the PCA file (`data/generated/patches.npz`) are git-ignored, so compose mounts them read-only from your checkout. Without them the API still starts and serves the dashboard files, and `POST /api/predict-tile` answers 503 with "No trained model is loaded". Create them with `python data/run_pipeline.py --work data/pipeline_run` and copy `model/` to `ml/models/cnn_run/` and `generated/patches.npz` to `data/generated/`.

## What was checked, and what was not
- **Checked:** `docker compose config` accepts docker-compose.yml. A clean virtual environment with only `api/requirements-runtime.txt` and exactly the files the Dockerfile copies started the API, and `/api/health`, `/api/dates` and `/api/risk-map` worked (copied exactly as the Dockerfile does; without the model files, `/api/predict-tile` correctly answers 503).
- **NOT checked:** `docker build` and `docker run`. The machine this was written on had the Docker client but no running daemon. The CPU torch install line, the health check and the mounts are untested. Treat the first build as the test and fix what it reports.
- The frontend is not containerised: serve `frontend/dist` (from `npm run build`) with any static server and open it with `?api=http://localhost:8000`.

## Integration check (raw scan to API to map)
    python data/run_pipeline.py --work /tmp/ts_run
    python scripts/integration_check.py --work /tmp/ts_run

It starts the API in a separate process and runs 8 checks: the model is loaded; dates, grids and value ranges match the pipeline's files; spectral signals have one value per date; a raw 135 x 135 x 200 scan sent to `/api/predict-tile` gives the same map as scanning it directly (largest difference 0.00005, which is the 4-decimal rounding in the JSON); a 300 x 300 tile processed in blocks gives the same map as scanning it whole (also 0.00005, 1.8 s); and on a new simulated farm the model's mean risk is 1.00 on visibly stressed pixels against 0.01 on healthy ones. All 8 passed on Dec 5. The last check shows how confident the model is on simulated data, not how accurate it would be on a real farm.
