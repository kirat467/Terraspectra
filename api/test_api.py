"""API tests. Run from the repository root: pytest api/test_api.py"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.main import BANDS, create_app  # noqa: E402

DATES = ["2026-10-06", "2026-10-13"]


@pytest.fixture()
def data_dir(tmp_path):
    (tmp_path / "farm_meta.json").write_text(json.dumps({"name": "Test farm", "grid": [2, 2]}))
    (tmp_path / "farm_fields.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    (tmp_path / "risk").mkdir()
    (tmp_path / "risk" / "risk_index.json").write_text(json.dumps({"dates": DATES, "latest": DATES[-1], "history": []}))
    for d in DATES:
        (tmp_path / "risk" / f"risk_{d}.json").write_text(json.dumps({"date": d, "rows": 2, "cols": 2, "risk": [[0.1, 0.2], [0.3, None]]}))
    return tmp_path


def mean_scan(block):                                    # pointwise stand-in for the model: mean reflectance of the pixel
    return block.mean(axis=2)


@pytest.fixture()
def client(data_dir):
    return TestClient(create_app(data_dir, scan_fn=mean_scan))


def tile_body(rows, cols, dtype="uint16", bands=BANDS, seed=0, **extra):
    rng = np.random.default_rng(seed)
    arr = (rng.integers(0, 10000, size=(rows, cols, bands)).astype("<u2") if dtype == "uint16" else rng.random((rows, cols, bands)).astype("<f4"))
    return {"rows": rows, "cols": cols, "bands": bands, "dtype": dtype, "data": base64.b64encode(arr.tobytes()).decode(), **extra}, arr


# ---- read endpoints
def test_health_dates_farm_fields(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["dates"] == 2 and h["model_loaded"] is True
    assert client.get("/api/dates").json() == {"dates": DATES, "latest": DATES[-1]}
    assert client.get("/api/farm").json()["name"] == "Test farm"
    assert client.get("/api/fields").json()["type"] == "FeatureCollection"
    assert client.get("/api/risk-index").json()["dates"] == DATES


def test_risk_map_latest_and_by_date(client):
    assert client.get("/api/risk-map").json()["date"] == DATES[-1]
    assert client.get("/api/risk-map", params={"date": DATES[0]}).json()["date"] == DATES[0]


def test_risk_map_errors(client):
    r = client.get("/api/risk-map", params={"date": "2020-01-01"})
    assert r.status_code == 404 and "2026-10-06" in r.json()["detail"]
    assert client.get("/api/risk-map", params={"date": "../../etc/passwd"}).status_code == 422
    assert client.get("/api/risk-map", params={"date": "10-06-2026"}).status_code == 422


def test_missing_files_give_helpful_404(tmp_path):
    c = TestClient(create_app(tmp_path, scan_fn=None))
    assert c.get("/api/health").json() == {"status": "ok", "version": "0.1.0", "dates": 0, "model_loaded": False}
    r = c.get("/api/dates")
    assert r.status_code == 404 and "not found" in r.json()["detail"]


def test_broken_json_is_a_500_with_a_message(data_dir):
    (data_dir / "risk" / f"risk_{DATES[0]}.json").write_text("{not json")
    r = TestClient(create_app(data_dir, scan_fn=None)).get("/api/risk-map", params={"date": DATES[0]})
    assert r.status_code == 500 and "not valid JSON" in r.json()["detail"]


def test_cors_allows_the_dev_server(client):
    r = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert client.get("/api/health", headers={"Origin": "http://127.0.0.1:4191"}).headers["access-control-allow-origin"] == "http://127.0.0.1:4191"
    assert "access-control-allow-origin" not in client.get("/api/health", headers={"Origin": "http://evil.example"}).headers


# ---- predict-tile
def test_predict_tile_uint16_matches_direct_scan(client):
    body, arr = tile_body(20, 30)
    r = client.post("/api/predict-tile", json=body)
    assert r.status_code == 200
    out = np.array(r.json()["risk"])
    assert out.shape == (20, 30) and r.json()["tiled"] is False
    assert np.allclose(out, np.clip((arr.astype(np.float32) / 10000).mean(axis=2), 0, 1), atol=1e-4)


def test_predict_tile_float32_and_scale(client):
    body, arr = tile_body(12, 12, dtype="float32")
    assert np.allclose(client.post("/api/predict-tile", json=body).json()["risk"], arr.mean(axis=2), atol=1e-4)
    body, arr = tile_body(12, 12, scale=20000.0)
    assert np.allclose(client.post("/api/predict-tile", json=body).json()["risk"], (arr / 20000.0).mean(axis=2), atol=1e-4)


def test_large_tile_is_tiled_and_gives_the_same_answer(client):
    body, arr = tile_body(300, 280)
    r = client.post("/api/predict-tile", json=body).json()
    assert r["tiled"] is True
    assert np.allclose(np.array(r["risk"]), (arr.astype(np.float32) / 10000).mean(axis=2), atol=1e-4)


@pytest.mark.parametrize("change, status", [({"rows": 4}, 422), ({"rows": 600}, 422), ({"bands": 100}, 422), ({"dtype": "int8"}, 422), ({"scale": 0}, 422),
                                           ({"data": "!!not base64!!"}, 422), ({"data": ""}, 422)])
def test_predict_tile_rejects_bad_requests(client, change, status):
    body, _ = tile_body(12, 12)
    assert client.post("/api/predict-tile", json={**body, **change}).status_code == status


def test_predict_tile_wrong_byte_count_says_what_was_expected(client):
    body, _ = tile_body(12, 12)
    body["cols"] = 13
    r = client.post("/api/predict-tile", json=body)
    assert r.status_code == 422 and "bytes" in r.json()["detail"]


def test_predict_tile_nan_rejected(client):
    body, arr = tile_body(12, 12, dtype="float32")
    arr[0, 0, 0] = np.nan
    body["data"] = base64.b64encode(arr.tobytes()).decode()
    assert client.post("/api/predict-tile", json=body).status_code == 422


def test_predict_tile_without_a_model_is_503(data_dir):
    body, _ = tile_body(12, 12)
    r = TestClient(create_app(data_dir, scan_fn=None)).post("/api/predict-tile", json=body)
    assert r.status_code == 503 and "train" in r.json()["detail"].lower()


# ---- the real model, when its files exist
ROOT = Path(__file__).resolve().parent.parent
HAS_MODEL = (ROOT / "ml" / "models" / "cnn_run" / "model.pth").exists() and (ROOT / "data" / "generated" / "patches.npz").exists()


@pytest.mark.skipif(not HAS_MODEL, reason="trained model files not present")
def test_real_model_scores_a_tile_and_a_large_tiled_scene(data_dir):
    sys.path.insert(0, str(ROOT / "data"))
    import make_large_scene as mls

    mls.generate(data_dir / "scene", size=300, step=5, strip=32)
    cube = np.load(data_dir / "scene" / "large_cube_5.npy")
    app = create_app(data_dir)
    c = TestClient(app)
    assert c.get("/api/health").json()["model_loaded"] is True
    whole = c.post("/api/predict-tile", json={"rows": 300, "cols": 300, "data": base64.b64encode(np.ascontiguousarray(cube).astype("<u2").tobytes()).decode()}).json()
    assert whole["tiled"] is True
    sub = c.post("/api/predict-tile", json={"rows": 64, "cols": 64, "data": base64.b64encode(np.ascontiguousarray(cube[:64, :64]).astype("<u2").tobytes()).decode()}).json()
    assert 0.0 <= np.array(whole["risk"]).min() and np.array(whole["risk"]).max() <= 1.0 and sub["tiled"] is False
