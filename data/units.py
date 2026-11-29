"""Pixel and area conversions in one place, so the dashboard, the risk files and the reports always agree.

One square metre is 1 / 4046.8564 acre. A pixel of side `pixel_size_m` metres covers pixel_size_m ** 2 square metres.
(The same constant is used by ml/src/risk_map.py and frontend/src/lib/zones.js.)
"""
SQ_M_PER_ACRE = 4046.8564
SQ_M_PER_HECTARE = 10000.0


def _check(pixel_size_m):
    if not pixel_size_m > 0:
        raise ValueError("Pixel size must be positive")


def acres_per_pixel(pixel_size_m):
    _check(pixel_size_m)
    return pixel_size_m ** 2 / SQ_M_PER_ACRE


def pixels_to_acres(pixels, pixel_size_m):
    if pixels < 0:
        raise ValueError("Pixel count cannot be negative")
    return pixels * acres_per_pixel(pixel_size_m)


def acres_to_pixels(acres, pixel_size_m):
    """Whole pixels needed to cover at least `acres` (rounds up)."""
    if acres < 0:
        raise ValueError("Area cannot be negative")
    per = acres_per_pixel(pixel_size_m)
    n = int(acres / per)
    return n if n * per >= acres - 1e-12 else n + 1


def acres_to_hectares(acres):
    return acres * SQ_M_PER_ACRE / SQ_M_PER_HECTARE


def hectares_to_acres(hectares):
    return hectares * SQ_M_PER_HECTARE / SQ_M_PER_ACRE
