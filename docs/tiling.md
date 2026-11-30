# Tiling large scenes (Week 4 preview)

`data/tiling.py` runs a function over a large scene one block at a time and stitches the result, so memory is the size of a tile instead of the scene. Benchmark: `python data/tiling_benchmark.py` (results in `docs/tiling_benchmark.json`).

## Two ways to stitch
- **Core + halo** (`process_tiled`): cut the scene into non-overlapping core blocks, process each with a border of extra pixels, keep only the core of the answer. If the border is wide enough the stitched map is **identical** to processing the whole scene. Use this for the patch-based CNN.
- **Blended overlap** (`process_blended`): tiles overlap and are mixed with linear weights that fall to zero at the seams. Exact for pixel-by-pixel functions, approximate for wider ones. Use it only when the function's reach is unknown.

## Rule for the halo
For a sliding 9 x 9 window with stride S, make the tile size and the halo multiples of S and set `halo = 8 + (S - 1)` or more. The window scanner adds one extra window at the far edge of every block; with a smaller halo that window reaches into the core and changes the answer (a test shows this: halo 8 at stride 4 differs, halo 12 does not).

## Measured (1024 x 1024 x 200 scene, 3D-CNN scan, stride 4, halo 12, CPU, 2 cores)
| Setting | Time | Peak memory | Largest difference from whole-scene map |
|---|---|---|---|
| Whole scene at once | 6.5 s | 2,515 MB | 0 |
| Tiles of 128 | 7.3 s | 978 MB | 0.0000007 |
| Tiles of 256 | 7.0 s | 1,107 MB | 0 |
| Tiles of 512 | 6.4 s | 1,409 MB | 0 |

Tiling cuts peak memory by 45 to 60 percent at about the same speed, and the map is the same to float rounding. Smaller tiles save more memory but re-process more border pixels (tile 128 does about 20 percent more work); 256 is a good default. Peak memory is the process's resident memory and includes torch itself (about 500 MB) and memory-mapped file pages, so the saving on the data alone is larger than shown.

## Limits
One scan, one machine, one run each. The first benchmark attempt used halo 8 and found differences up to 0.2; the cause is the stride rule above. Blended mode was tested on small synthetic functions only. A tiled API endpoint (Week 4) should pass the tile and halo sizes to this module and validate that they follow the rule.
