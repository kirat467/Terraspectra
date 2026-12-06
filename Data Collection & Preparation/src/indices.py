"""Vegetation indices computed from a reflectance cube (bands, H, W) and its wavelengths (nm)."""
import numpy as np


def _band(cube, wavelengths, nm, tol=25):
    """Band closest to `nm`, or None when the sensor has no band within `tol` nm."""
    i = int(np.argmin(np.abs(np.asarray(wavelengths) - nm)))
    return cube[i] if abs(wavelengths[i] - nm) <= tol else None


def _nd(a, b):
    return (a - b) / (a + b + 1e-8)


def ndvi(cube, wavelengths):
    """Normalized difference vegetation index (NIR 800 nm, red 670 nm)."""
    return _nd(_band(cube, wavelengths, 800), _band(cube, wavelengths, 670))


def compute_indices(cube, wavelengths):
    """All indices the sensor can support. Returns {name: 2-D array}."""
    b = {nm: _band(cube, wavelengths, nm) for nm in
         (445, 480, 531, 570, 670, 680, 705, 720, 750, 790, 800, 860, 1240)}
    out = {}
    if b[800] is not None and b[670] is not None:
        out["NDVI"] = _nd(b[800], b[670])
    if b[531] is not None and b[570] is not None:
        out["PRI"] = _nd(b[531], b[570])
    if b[750] is not None and b[705] is not None:
        out["RE_NDVI"] = _nd(b[750], b[705])
    if b[790] is not None and b[720] is not None:
        out["NDRE"] = _nd(b[790], b[720])
    if b[800] is not None and b[670] is not None and b[480] is not None:
        out["EVI"] = np.clip(2.5 * (b[800] - b[670]) / (b[800] + 6 * b[670] - 7.5 * b[480] + 1), -1, 2)
    if b[860] is not None and b[1240] is not None:
        out["NDWI"] = _nd(b[860], b[1240])
    if b[800] is not None and b[445] is not None and b[680] is not None:
        out["SIPI"] = np.clip((b[800] - b[445]) / (b[800] - b[680] + 1e-8), -2, 5)
    return out
