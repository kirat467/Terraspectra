import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_pipeline as rp  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def make_risk_dir(tmp_path, dates=("2026-10-06", "2026-10-13"), rows=2, cols=3, signals=True):
    for d in dates:
        (tmp_path / f"risk_{d}.json").write_text(json.dumps({"date": d, "rows": rows, "cols": cols, "bounds": [0, 0, 1, 1], "summary": {}, "zones": [], "horizon_days": 21,
                                                              "risk": [[0.1, None, 0.9]] * rows}))
    idx = {"dates": list(dates), "latest": dates[-1], "history": []}
    if signals:
        idx["signals"] = {"ndvi": {"label": "NDVI", "healthy": [0.8] * len(dates), "outbreak": [0.7] * len(dates)}}
    (tmp_path / "risk_index.json").write_text(json.dumps(idx))
    return tmp_path


def test_stage_commands_keep_every_output_under_the_work_folder(tmp_path):
    cmds = rp.commands(tmp_path / "w", ROOT / "frontend" / "public" / "data")
    assert list(cmds) == rp.STAGES[:-1]
    for name, cmd in cmds.items():
        outs = [cmd[i + 1] for i, c in enumerate(cmd) if c in ("--out", "--out-dir", "--docs", "--figure", "--risk-index")]
        assert outs and all(str(tmp_path / "w") in o for o in outs), name


def test_valid_files_pass(tmp_path):
    assert rp.validate_outputs(make_risk_dir(tmp_path)) == []


def test_validation_finds_problems(tmp_path):
    d = make_risk_dir(tmp_path)
    (d / "risk_2026-10-13.json").unlink()
    assert any("missing" in p for p in rp.validate_outputs(d))
    d2 = make_risk_dir(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, signals=False)
    assert any("no spectral signals" in p for p in rp.validate_outputs(d2))


def test_validation_checks_grid_and_value_range(tmp_path):
    d = make_risk_dir(tmp_path)
    meta = tmp_path / "farm_meta.json"
    meta.write_text(json.dumps({"grid": [5, 5]}))
    assert any("differs from the farm" in p for p in rp.validate_outputs(d, meta))
    f = d / "risk_2026-10-06.json"
    m = json.loads(f.read_text()); m["risk"][0][0] = 1.5; f.write_text(json.dumps(m))
    assert any("outside 0 to 1" in p for p in rp.validate_outputs(d))


def test_validation_of_empty_folder(tmp_path):
    assert rp.validate_outputs(tmp_path) and "missing" in rp.validate_outputs(tmp_path)[0]


def test_dry_run_prints_every_stage_and_runs_nothing(tmp_path):
    out = subprocess.run([sys.executable, str(ROOT / "data" / "run_pipeline.py"), "--work", str(tmp_path / "w"), "--dry-run"], capture_output=True, text=True)
    assert out.returncode == 0 and all(f"=== {s} ===" in out.stdout for s in rp.STAGES)
    assert not (tmp_path / "w" / "generated").exists()


def test_check_only_fails_loudly_on_empty_work_folder(tmp_path):
    p = subprocess.run([sys.executable, str(ROOT / "data" / "run_pipeline.py"), "--work", str(tmp_path / "w"), "--only", "check"], capture_output=True, text=True)
    assert p.returncode != 0 and "not valid" in (p.stderr + p.stdout)
