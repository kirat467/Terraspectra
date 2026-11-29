import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation as ab  # noqa: E402


def report(f1s, acc=0.9):
    names = ["healthy", "early_stress", "visible_stress"]
    return {"per_class": {n: {"precision": f, "recall": f, "f1": f, "patches": 10} for n, f in zip(names, f1s)}, "accuracy": acc}


def test_macro_f1_is_the_mean_of_the_classes():
    assert ab.macro_f1(report([1.0, 0.5, 0.0])) == pytest.approx(0.5)


def test_summarise_picks_the_columns_the_tables_use():
    s = ab.summarise(report([0.9, 0.8, 0.1]))
    assert s["visible_recall"] == 0.1 and s["early_recall"] == 0.8 and s["accuracy"] == 0.9


def test_aggregate_gives_mean_and_spread_over_seeds():
    raw = {"results": {"m": [ab.summarise(report([0.9, 0.8, 0.2])), ab.summarise(report([0.9, 0.8, 0.4]))]}}
    out = ab.aggregate(raw)["m"]
    assert out["visible_recall"]["mean"] == pytest.approx(0.3) and out["visible_recall"]["sd"] == pytest.approx(0.1) and out["runs"] == 2


def test_logistic_separates_an_easy_problem():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 60)
    F = rng.normal(size=(180, 4)) + y[:, None] * 3
    pred = ab.logistic(F, y, F)
    assert (pred == y).mean() > 0.9


def test_chart_writes_a_file(tmp_path):
    raw = {"results": {"a": [ab.summarise(report([0.9, 0.8, 0.2]))], "b": [ab.summarise(report([0.9, 0.6, 0.1]))]}}
    ab.chart(ab.aggregate(raw), tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 3000
