"""Cleaning steps for hyperspectral cubes shaped (bands, height, width)."""
import numpy as np


def bad_band_indices(wavelengths, ranges_nm):
    """Indices of bands that fall inside any water-absorption range (nm)."""
    wavelengths = np.asarray(wavelengths)
    inside = np.zeros(len(wavelengths), dtype=bool)
    for lo, hi in ranges_nm:
        inside |= (wavelengths >= lo) & (wavelengths <= hi)
    return np.where(inside)[0]


def remove_bands(cube, wavelengths, bad_idx):
    """Drop the bands in `bad_idx`. Returns (cube, wavelengths, kept_indices)."""
    keep = np.setdiff1d(np.arange(cube.shape[0]), bad_idx)
    return cube[keep], np.asarray(wavelengths)[keep], keep


def noisy_bands(cube, z=3.0):
    """Bands whose standard deviation is an outlier compared with the other bands."""
    stds = np.nanstd(cube, axis=(1, 2))
    zs = (stds - np.nanmean(stds)) / (np.nanstd(stds) + 1e-8)
    return np.where(np.abs(zs) > z)[0]


def local_noise_bands(samples, z=3.0):
    """Noisy bands from a (bands, pixels) sample: deviation of each band from the mean of its two neighbours."""
    noise = np.zeros(samples.shape[0])
    noise[1:-1] = np.abs(samples[1:-1] - 0.5 * (samples[:-2] + samples[2:])).mean(axis=1)
    noise[0], noise[-1] = noise[1], noise[-2]
    zs = (noise - noise.mean()) / (noise.std() + 1e-12)
    return np.where(zs > z)[0]


def clip_reflectance(cube, scale=10000):
    """Scale integer reflectance to 0..1 and clip."""
    return np.clip(cube / scale, 0.0, 1.0)


def fill_nan_spectral(cube):
    """Linearly interpolate NaN gaps along the spectrum of every pixel."""
    b, h, w = cube.shape
    flat = cube.reshape(b, -1)
    x = np.arange(b)
    for i in range(flat.shape[1]):
        col = flat[:, i]
        m = np.isnan(col)
        if m.any() and (~m).sum() > 2:
            col[m] = np.interp(x[m], x[~m], col[~m])
    return flat.reshape(b, h, w)
