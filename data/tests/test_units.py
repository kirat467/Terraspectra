import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ml" / "src"))
import units as u  # noqa: E402


def test_known_values():
    assert u.acres_per_pixel(15) == pytest.approx(0.055599, abs=1e-5)     # a 15 m pixel
    assert u.pixels_to_acres(135 * 135, 15) == pytest.approx(1013.3, abs=0.1)     # the whole simulated farm
    assert u.acres_per_pixel(60) == pytest.approx(0.88958, abs=1e-4)      # an EMIT pixel


def test_round_trip_and_rounding_up():
    assert u.acres_to_pixels(u.pixels_to_acres(37, 15), 15) == 37
    assert u.acres_to_pixels(5, 15) == 90                                  # 5 acres needs 90 pixels (89.9 rounds up)
    assert u.pixels_to_acres(90, 15) >= 5 > u.pixels_to_acres(89, 15)
    assert u.acres_to_pixels(0, 15) == 0


def test_hectare_conversion():
    assert u.acres_to_hectares(1) == pytest.approx(0.404686, abs=1e-6)
    assert u.hectares_to_acres(u.acres_to_hectares(7.5)) == pytest.approx(7.5)


@pytest.mark.parametrize("bad", [0, -15])
def test_bad_pixel_size(bad):
    with pytest.raises(ValueError):
        u.acres_per_pixel(bad)


def test_negative_inputs_rejected():
    with pytest.raises(ValueError):
        u.pixels_to_acres(-1, 15)
    with pytest.raises(ValueError):
        u.acres_to_pixels(-1, 15)


def test_same_constant_as_risk_map():
    import risk_map
    assert risk_map.SQ_M_PER_ACRE == u.SQ_M_PER_ACRE
