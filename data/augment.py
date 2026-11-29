"""Augmentation for spectral patches: random noise, brightness change and band dropout, to make a model less sensitive to sensor noise and lighting.

Works on arrays shaped (N, h, w, components) (the patches in patches.npz) or any array whose last axis is spectral. Always apply it to
TRAINING patches only, after splitting and after standardising; never to validation or test. Each call takes a `seed` so runs repeat.

    noise_std     standard deviation of Gaussian noise added to every value, in standardised units (0.05 is small)
    brightness    per-patch multiplier drawn from 1 +/- brightness (illumination changes scale a spectrum)
    drop_fraction share of spectral components set to zero in each patch
    copies        how many augmented copies of every patch to add (the originals are kept)
"""
import numpy as np


def augment(X, y, noise_std=0.05, brightness=0.05, drop_fraction=0.0, copies=1, seed=0):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    if X.ndim < 2 or len(X) != len(y):
        raise ValueError("X must have a leading sample axis matching y")
    if noise_std < 0 or brightness < 0 or not 0 <= drop_fraction < 1 or copies < 0:
        raise ValueError("Invalid augmentation settings")
    rng = np.random.default_rng(seed)
    out_x, out_y = [X], [y]
    for _ in range(copies):
        a = X + rng.normal(0.0, noise_std, size=X.shape).astype(np.float32) if noise_std else X.copy()
        if brightness:
            scale = 1.0 + rng.uniform(-brightness, brightness, size=(len(X),) + (1,) * (X.ndim - 1)).astype(np.float32)
            a = a * scale
        if drop_fraction:
            keep = rng.random(size=(len(X),) + (1,) * (X.ndim - 2) + (X.shape[-1],)) >= drop_fraction
            a = a * keep
        out_x.append(a.astype(np.float32))
        out_y.append(y)
    return np.concatenate(out_x), np.concatenate(out_y)
