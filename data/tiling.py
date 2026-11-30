"""Tiling: run a function over a large scene in pieces and stitch the answers into one map, so memory stays at the size of one tile.

Two ways to stitch:

  process_tiled(..., halo=H)      "core + halo". The scene is cut into non-overlapping CORE blocks. Each block is processed together with a
                                  border of H extra pixels (the halo) so the function sees its surroundings, and only the core of the answer
                                  is kept. If H is at least the function's reach (for a 9 x 9 patch window, 8 pixels), the stitched map is
                                  IDENTICAL to processing the whole scene at once. This is the one to use for the patch-based CNN.

  process_blended(..., overlap=O) tiles overlap by O pixels and are mixed with linear weights that fall to zero at the seams. It is exact for
                                  functions that look at one pixel at a time and approximate for functions with a wider reach; use it when
                                  the reach is unknown or cannot be given a halo.

`read(r0, r1, c0, c1)` returns the (rows, cols, bands) array for that window (for example a slice of a memory-mapped cube) and
`fn(block)` returns (rows, cols) or (rows, cols, k) for it.
"""
import numpy as np


def starts(length, step):
    if length <= 0 or step <= 0:
        raise ValueError("Length and tile size must be positive")
    return list(range(0, length, step))


def core_blocks(shape, tile):
    """Non-overlapping (r0, r1, c0, c1) blocks that cover the scene."""
    h, w = shape
    return [(r, min(r + tile, h), c, min(c + tile, w)) for r in starts(h, tile) for c in starts(w, tile)]


def process_tiled(read, shape, fn, tile=256, halo=8):
    if halo < 0:
        raise ValueError("Halo cannot be negative")
    h, w = shape
    out = None
    for r0, r1, c0, c1 in core_blocks(shape, tile):
        er0, er1, ec0, ec1 = max(0, r0 - halo), min(h, r1 + halo), max(0, c0 - halo), min(w, c1 + halo)
        res = np.asarray(fn(read(er0, er1, ec0, ec1)))
        if res.shape[:2] != (er1 - er0, ec1 - ec0):
            raise ValueError("fn must return one value per pixel of the block it was given")
        res = res.reshape(res.shape[0], res.shape[1], -1)
        if out is None:
            out = np.zeros((h, w, res.shape[2]), dtype=np.float32)
        out[r0:r1, c0:c1] = res[r0 - er0:r1 - er0, c0 - ec0:c1 - ec0]
    return out[..., 0] if out.shape[2] == 1 else out


def feather(rows, cols, overlap, at_top, at_bottom, at_left, at_right):
    """Weights that ramp from near 0 to 1 over `overlap` pixels at every seam; scene borders keep weight 1."""
    def ramp(n, lo_seam, hi_seam):
        v = np.ones(n, dtype=np.float64)
        k = min(overlap, n)
        if overlap > 0:
            edge = (np.arange(k) + 0.5) / overlap
            if lo_seam:
                v[:k] = np.minimum(v[:k], edge)
            if hi_seam:
                v[n - k:] = np.minimum(v[n - k:], edge[::-1])
        return v

    return np.outer(ramp(rows, not at_top, not at_bottom), ramp(cols, not at_left, not at_right))


def process_blended(read, shape, fn, tile=256, overlap=32):
    h, w = shape
    if not 0 <= overlap < tile:
        raise ValueError("Overlap must be at least 0 and smaller than the tile")
    step = tile - overlap
    rs = [r for r in starts(h, step) if r == 0 or r + overlap < h] or [0]
    cs = [c for c in starts(w, step) if c == 0 or c + overlap < w] or [0]
    total = count = None
    for r in rs:
        for c in cs:
            r0, r1, c0, c1 = r, min(r + tile, h), c, min(c + tile, w)
            res = np.asarray(fn(read(r0, r1, c0, c1)), dtype=np.float64)
            res = res.reshape(res.shape[0], res.shape[1], -1)
            if total is None:
                total, count = np.zeros((h, w, res.shape[2])), np.zeros((h, w, 1))
            wt = feather(r1 - r0, c1 - c0, overlap, r0 == 0, r1 == h, c0 == 0, c1 == w)[..., None]
            total[r0:r1, c0:c1] += res * wt
            count[r0:r1, c0:c1] += wt
    out = (total / count).astype(np.float32)
    return out[..., 0] if out.shape[2] == 1 else out
