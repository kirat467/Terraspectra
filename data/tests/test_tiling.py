import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ml" / "src"))
import tiling as t  # noqa: E402

RNG = np.random.default_rng(0)
CUBE = RNG.random((70, 83, 6)).astype(np.float32)          # odd sizes on purpose: tiles never divide the scene evenly
READ = lambda r0, r1, c0, c1: CUBE[r0:r1, c0:c1]


def box_reach(block, reach=2):
    """A function that looks `reach` pixels around each pixel (mean of the window that fits), like a patch model does."""
    h, w = block.shape[:2]
    pad = np.pad(block.sum(axis=2), reach, mode="edge")
    return np.stack([pad[i:i + h, j:j + w] for i in range(2 * reach + 1) for j in range(2 * reach + 1)]).mean(axis=0)


def test_core_blocks_cover_scene_exactly_once():
    cover = np.zeros((70, 83), int)
    for r0, r1, c0, c1 in t.core_blocks((70, 83), 32):
        cover[r0:r1, c0:c1] += 1
    assert (cover == 1).all()


def test_pixelwise_function_is_identical_for_any_tile_size_and_halo():
    full = CUBE.sum(axis=2)
    for tile in (16, 32, 100):
        for halo in (0, 5):
            assert np.allclose(t.process_tiled(READ, (70, 83), lambda b: b.sum(axis=2), tile, halo), full)


def window_mean(block, patch=5):
    """Mean over every patch x patch window that covers a pixel (windows must lie inside the block), like risk_map.scan_disease_map at stride 1."""
    h, w = block.shape[:2]
    s = block.sum(axis=2)
    tot, cnt = np.zeros((h, w)), np.zeros((h, w))
    for r in range(h - patch + 1):
        for c in range(w - patch + 1):
            v = s[r:r + patch, c:c + patch].mean()
            tot[r:r + patch, c:c + patch] += v
            cnt[r:r + patch, c:c + patch] += 1
    return tot / cnt


def test_halo_at_least_the_reach_gives_the_exact_full_scene_answer():
    full = window_mean(CUBE)
    tiled = t.process_tiled(READ, (70, 83), window_mean, tile=24, halo=4)                # a 5 x 5 window reaches 4 pixels
    assert np.abs(tiled - full).max() < 1e-5


def test_halo_smaller_than_the_reach_is_not_exact():
    full = window_mean(CUBE)
    assert np.abs(t.process_tiled(READ, (70, 83), window_mean, tile=24, halo=1) - full).max() > 1e-3


def test_blended_is_exact_for_pixelwise_functions():
    assert np.allclose(t.process_blended(READ, (70, 83), lambda b: b.sum(axis=2), tile=32, overlap=8), CUBE.sum(axis=2), atol=1e-5)


def test_blended_error_is_small_for_wider_reach_and_shrinks_with_overlap():
    full = box_reach(CUBE)
    e8 = np.abs(t.process_blended(READ, (70, 83), box_reach, 32, 8) - full).max()
    e16 = np.abs(t.process_blended(READ, (70, 83), box_reach, 32, 16) - full).max()
    assert e16 <= e8 < 0.5 * np.abs(full).max()


def test_multichannel_output_shape():
    out = t.process_tiled(READ, (70, 83), lambda b: b[..., :3], tile=32, halo=2)
    assert out.shape == (70, 83, 3) and np.allclose(out, CUBE[..., :3])


def test_bad_inputs():
    with pytest.raises(ValueError):
        t.process_tiled(READ, (70, 83), lambda b: b.sum(axis=2), tile=0)
    with pytest.raises(ValueError):
        t.process_tiled(READ, (70, 83), lambda b: np.zeros((1, 1)), tile=32)
    with pytest.raises(ValueError):
        t.process_blended(READ, (70, 83), lambda b: b.sum(axis=2), tile=32, overlap=32)


def test_works_with_the_real_patch_scanner():
    import risk_map

    cube = RNG.random((40, 45, 4)).astype(np.float32)
    predict = lambda p: p.mean(axis=(1, 2, 3, 4))
    scan = lambda b: risk_map.scan_disease_map(b, predict, patch_size=9, stride=1)
    full = scan(cube)
    tiled = t.process_tiled(lambda r0, r1, c0, c1: cube[r0:r1, c0:c1], (40, 45), scan, tile=16, halo=8)
    assert np.abs(tiled - full).max() < 1e-5


def test_stride_needs_a_halo_of_reach_plus_stride_minus_one():
    import risk_map

    cube = RNG.random((60, 70, 4)).astype(np.float32)
    predict = lambda p: p.mean(axis=(1, 2, 3, 4))
    scan = lambda b: risk_map.scan_disease_map(b, predict, patch_size=9, stride=4)
    full = scan(cube)
    read = lambda r0, r1, c0, c1: cube[r0:r1, c0:c1]
    assert np.abs(t.process_tiled(read, (60, 70), scan, tile=20, halo=12) - full).max() < 1e-5
    assert np.abs(t.process_tiled(read, (60, 70), scan, tile=20, halo=8) - full).max() > 1e-4        # the extra edge window leaks into the core
