"""Ponds are water, not crop: they must be nodata (-1) in every scan, even where the outbreak's severity map is high."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import make_scene  # noqa: E402


def test_pond_pixels_are_nodata_in_every_scan():
    _, _, _, scenes = make_scene.build_scenes(ROOT / "frontend" / "public" / "data")
    pond = make_scene.pond_mask(*scenes[0]["label"].shape)
    assert pond.sum() > 50
    for s in scenes:
        assert (s["label"][pond] == -1).all()


def test_a_pond_inside_the_outbreak_is_not_counted_as_visible_stress():
    # the third pond (x=112, y=99) lies inside the secondary outbreak: its severity is high, its label must still be -1
    _, _, _, scenes = make_scene.build_scenes(ROOT / "frontend" / "public" / "data")
    last = scenes[-1]
    assert last["severity"][99, 112] > 0.3
    assert last["label"][99, 112] == -1
