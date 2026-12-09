# Throughput: scanned vs primitive objects

Question: how much does using a scanned object (instead of a box primitive) cost in simulation throughput, and
how much of that is **collision** (physics) vs **visual** (rendering)? And how far can decimating the mesh and
texture close the gap?

## Design
- 25 parallel envs (5×5 grid, 1 m spacing). Each env: the object + 5 spheres (r 2 cm, 50 g) re-thrown at it every 0.75 s.
- Physics 240 Hz, 4 substeps per env step (60 Hz control).
- Variants from `tools/make_variants.py` (book_scan):
  - collision: `box` (OBB fitted to the scan), `hull` (single convex hull ≤64 verts), `decomp` (4 convex pieces)
  - visual: `box_plain`, `box_scantex` (box with the scan's colours baked on, 1024 px), `scan_full` (151,920 faces,
    8192 px), `scan_{20k,5k,1k}_{t2048,t512,t128,plain}` (quadric decimation + xatlas re-bake)
- Isolation: **collision sweep** with visual fixed to `box_plain`; **visual sweep** with collision fixed to `box`;
  then end-to-end combinations.

## Results — MuJoCo 3.17.0, CPU, single thread (build machine, Nov 12 2026)
Physics (visual geoms have contype=0, so physics is identical across visual variants):

| collision | env-steps/s (25 envs) | vs box | real-time × | mean contacts |
|---|---|---|---|---|
| box | 9,077 | 1.00 | 6.1 | 182 |
| hull (≤64 v) | 10,468 | 1.15 | 7.0 | 148 |
| decomp (4 pieces) | 7,888 | 0.87 | 5.3 | 162 |

Rendering, 25 cameras × 128 px per frame, collision fixed to box. **Software rasteriser (no GPU on the build machine)
— absolute FPS is meaningless for Isaac/RTX; only the trend is informative.**

| visual | faces | texture px | FPS (25 cams) | vs box_plain |
|---|---|---|---|---|
| box_plain | 12 | – | 11.2 | 1.00 |
| box_scantex | 12 | 1024 | 11.9 | 1.06 |
| scan_1k_plain | 1,000 | – | 10.0 | 0.89 |
| scan_1k_t128 | 1,000 | 128 | 9.0 | 0.80 |
| scan_5k_t512 | 5,000 | 512 | 4.9 | 0.44 |
| scan_20k_plain | 20,000 | – | 1.7 | 0.15 |
| scan_20k_t2048 | 20,000 | 2048 | 1.6 | 0.14 |
| scan_full | 151,920 | 8192 | 0.2 | 0.02 |

Takeaways (MuJoCo):
1. **Collision cost is small** and not monotonic in "realism": a single hull was *faster* than the box (box–box
   contacts generate more contact points: 182 vs 148); 4-piece decomposition costs 13 %.
2. **Visual cost is dominated by face count**, texture size barely matters (20k plain ≈ 20k textured). A 1k-face
   scan with a 128 px texture is within ~20 % of the plain box and still looks like the book
   (`results/variants_book_scan.png`). The box with the scan's texture baked on costs nothing extra.
3. Single runs; expect ±5 % run-to-run. Re-run with `--steps 2000` for tighter numbers.

## Results — Isaac Lab v3.0.0-EA / Isaac Sim 6.1.0, PhysX (GPU), NVIDIA RTX A5000 24 GB (Oscar, Nov 12 2026)
Setup: 25 envs (5×5, 1 m), 240 Hz physics, 4 substeps per env-step, 600 timed steps after 120 warm-up, 4 CPU cores,
driver 575.57 (Isaac Lab recommends ≥ 580.95; ran without errors). 3 repeats, each a separate job on a **different**
A5000 node (gpu2257/2609/2259; shared "mixed" nodes), so the spread includes node-to-node variation.
Camera = one tiled `Camera` (Isaac Lab 3.0: `TiledCamera` is now an alias of `Camera`), 25 tiles × 128 px RGB, rendered
every env-step. Raw: `results/isaac_book_scan_20261112_run{0,1,2}.jsonl`; full table: `results/isaac_book_scan_20261112.md`.

**Physics-only, collision sweep** (visual = box_plain; 3 runs each):

| collision | env-steps/s | spread | vs box | MuJoCo vs box |
|---|---|---|---|---|
| box | 2,337 | 2,104–2,628 (±11 %) | 1.00 | 1.00 (9,077 env-steps/s) |
| hull (≤64 v) | 2,735 | 2,151–3,129 (±18 %) | 1.17 | 1.15 |
| decomp (4 pieces) | 2,188 | 1,891–2,671 (±18 %) | 0.94 | 0.87 |

**Tiled camera, visual sweep** (collision = box; 3 runs each). Frames/s = env-steps/s ÷ 25:

| visual | faces | texture px | env-steps/s | spread | vs box_plain | MuJoCo vs box_plain (CPU raster) |
|---|---|---|---|---|---|---|
| box_plain | 12 | – | 481 (19.2 fps) | ±15 % | 1.00 | 1.00 |
| box_scantex | 12 | 1024 | 484 | ±13 % | 1.01 | 1.06 |
| scan_1k_t128 | 1,000 | 128 | 505 | ±8 % | 1.05 | 0.80 |
| scan_1k_t2048 | 1,000 | 2048 | 510 | ±6 % | 1.06 | – |
| scan_5k_t128 / t2048 | 5,000 | 128 / 2048 | 504 / 510 | ±6 % | 1.05 / 1.06 | 0.44 (t512) |
| scan_20k_plain / t128 / t2048 | 20,000 | – / 128 / 2048 | 473 / 479 / 494 | ±7–13 % | 0.98–1.03 | 0.15 / – / 0.14 |
| scan_full | 151,920 | 8192 | 474 (19.0 fps) | ±11 % | 0.99 | 0.02 |
| end-to-end decomp + scan_full / 5k_t512 / 1k_t128 | | | 472 / 482 / 499 | ±3–12 % | 0.98–1.04 | – |

Takeaways (Isaac), each with how sure we are:
1. **Visual cost is not measurable at this scale.** Every visual variant, including the 152k-face scan with an 8k texture,
   is within 0.98–1.06× of the plain box, inside the ±6–15 % run-to-run spread. Rendering costs ~41 ms per frame
   (52 ms/step with camera vs 10.7 ms without) independent of the mesh: fixed RTX/tiled-camera overhead dominates.
   For 25 objects at 128 px, **use the full scan visual; decimating buys nothing in Isaac** (it does in MuJoCo, where
   scan_full renders 50× slower than the box). Untested: larger tiles, many more envs/objects.
2. **Collision ordering matches MuJoCo** (hull fastest, decomposition slowest), but box vs hull vs decomp differ by less
   than the spread, so this is *suggestive, not established*. Noise floor check: physics-only runs of the visual
   sweep (identical physics by construction, single runs on one node) ranged 0.91–1.17× of that node's box run.
3. **At 25 envs Isaac physics is ~4× slower than MuJoCo on one CPU thread** (2,337 vs 9,077 env-steps/s). The GPU is
   mostly idle; per-step Python/launch overhead dominates, which also hides object differences. Isaac's advantage needs
   hundreds–thousands of envs (not run).
4. **Rendering: Isaac (GPU RTX) is ~1.7× faster than MuJoCo's software rasteriser on the box and ~95× on the full scan**
   (19.0 vs 0.2 fps for 25 × 128 px). Not like-for-like (MuJoCo had no GPU), so treat as indicative only.

Caveats: the spheres mostly land on the book's top face (aim = centre, descending ~42°), so the book moves only ~7 mm
(`obj_xy_disp_mean_m`); contacts still occur every throw (verified in frames), but it is a light pelting. RTX's denoiser
(NGX/DLSS) fails to start in the container (`Failed to create NGX context`), so frames are grainy; the render cost
measured is without the denoiser. Visual-sweep physics-only cases ran once (approved shortcut); `box:scan_*_t512`
dropped from the visual sweep (approved shortcut).

## Videos (Isaac, Nov 13 2026)
`slurm/isaac_video.sbatch` → `benchmarks/isaac_video.py`: 25 envs as a 5×5 mosaic of 256 px tiles, 300 frames (5 s, 60 fps).
Objects converted from their MuJoCo files by `tools/object_to_usd.py` (mass/inertia/collision kept; friction = PhysX default).
- Side throw (spheres arrive horizontally at 2.5 m/s at the object's height; video-only, the benchmark keeps its top-down lob):
  `videos/{book_scan,football,pencil,joycon}_side.mp4` (1280 px) and `videos/web/*_side.mp4` (960 px). Job 9007600.
- Top-down lob (same as the benchmark): `videos/{book_scan,football,pencil,joycon}.mp4`; job 9000975.
- Benchmark cases: `videos/box__box_plain.mp4`, `videos/decomp__scan_5k_t512.mp4`.
Known artefacts: grain (NGX/DLSS denoiser fails in the container); a lime-green ~5 cm square on the floor at each env
origin, not a prim in the env (checked with `isaac_video.py --dump`, job 9007597) — source not yet found.

## MeshLab-decimated visual meshes (Nov 14 2026)
`tools/decimate_meshlab.py` (job 9087140): pymeshlab 2023.12.post3, filter `meshing_decimation_quadric_edge_collapse_with_texture`
(quadric edge collapse with texture-coordinate-aware cost; original UVs and texture image kept, no re-unwrap/re-bake),
target 5,000 faces. Only the visual mesh changes; collision, mass, inertia and the throw are identical to the full-mesh set.
Surface error = MeshLab Hausdorff distance, decimated → original, 200k samples (measured):

| object | faces before → after | Hausdorff max | mean | object bbox diagonal |
|---|---|---|---|---|
| book_scan | 151,920 → 5,000 | 1.96 mm | 0.086 mm | 261.9 mm |
| football | 522,908 → 5,000 | 2.24 mm | 0.193 mm | 358.6 mm |
| pencil | 23,040 → 5,000 | 1.09 mm | 0.046 mm | 171.2 mm |
| joycon_v3 | 60,000 → 5,000 | 0.29 mm | 0.012 mm | 109.1 mm |

Meshes: `decimated_meshlab5k/<object>/visual.obj` (+ texture, `manifest.json`). Videos (job 9087141, side throw):
`videos/{book_scan,football,pencil,joycon}_decimated_meshlab5k_side.mp4` (+ `videos/web/`); full-mesh counterparts are
`videos/<object>_side.mp4`. Throughput of these meshes was not benchmarked (the book_scan `scan_5k_*` variants, decimated
by the same quadric method but re-textured, cost 1.00–1.06× the box with a camera).

## Articulated drawer at 1,024 envs (Isaac Lab 2.3.2 / Isaac Sim 5.1) — in progress
Our kitchenette drawer (`articulated/drawer`, variants `boxes` / `real_hi` / `real_lo`) vs Isaac's Sektion cabinet,
1,024 envs, drawer driven open/shut, 4 bouncing baseballs per env; design and metrics in
[ARTICULATED.md](ARTICULATED.md#4-benchmark-1024-drawers-bouncing-balls-openshut). Smoke test (16 envs) so far:
Sektion 560 env-steps/s, tracking RMS 3.3 % of travel, no limit overrun, tunnelling or NaN. Results table to follow.
