# Real-to-sim workflow: photos → simulation-ready object (MuJoCo + Isaac)

```
capture (CAPTURE_PROTOCOL.md)
  → photogrammetry: COLMAP SfM → OpenMVS dense depth → fused point cloud
  → object isolation (ROI masks, support-plane cut)
  → solid model: (a) traced surface  or  (b) scan-fitted parametric model
  → texture (OpenMVS TextureMesh, seam leveling OFF) + clean-up
  → scale (scale bar, or a spec dimension) + mass (scale, or estimate)
  → scan_to_sim.py: MuJoCo XML + URDF, convex-decomposition collision, resting pose, drop test
  → make_variants.py: LOD / texture / collision variants for throughput work
  → pelt videos (MuJoCo pelt_video.py, Isaac isaac_pelt.py) and benchmarks (benchmarks/)
```

## 1. Photogrammetry (CPU; Oscar batch node — `slurm/photogrammetry.sbatch`)
| Step | Script | Notes |
|---|---|---|
| HEIC → JPEG | `pipelines/photogrammetry/*/convert.py` | `MAX_PX` = long side. 1600 px was the limit on a 2-CPU box; use 3200–4032 on Oscar |
| SfM | `sfm.py` (pycolmap) | SIFT ≤ 3000 feats (each point stores 2 orientations, so ~1.7× is stored), exhaustive matching, `PER_FOLDER` cameras (one per image size), SIMPLE_RADIAL. Check: 1 model, ≥95 % registered |
| ROI masks | `roi_masks.py` (pencil), `roi_box.py` (Joy-Con) | Find the object in the sparse cloud (colour + height above RANSAC support plane), project a 3-D capsule/box into every undistorted image → `<img>.mask.png` |
| Dense | OpenMVS `InterfaceCOLMAP` → `DensifyPointCloud --ignore-mask-label 0` | ~3 h on 2 CPUs for 266 × 1600 px. Its fusion needs >7 GB RAM; if killed, `fuse_dmaps.py` fuses the saved `.dmap`s inside the ROI with ~2 GB |
| Mesh | `ReconstructMesh` or our own solids (below) | |

## 2. Solid model
Photos never see the underside of an object resting on a surface, so every model has an *assumed* bottom. Record it.

**(a) Traced surface (closest to the data)**
- Pencil: `clean_on_table.py` (cut below table, trim, close) → `loft.py` (240 convex cross-sections → watertight).
- Joy-Con v2: `joycon_solid.py` — height field over the footprint in the object's own face-plane frame
  (median per 0.43 mm cell), outline trimmed by photo votes (`--carve`: cells that near-overhead photos see as
  background are removed), face snapped to its plane within ±0.8 mm (`--flat-mm`), black controls kept as scanned,
  one consistent rim profile, Taubin smoothing, back at spec thickness.

**(b) Scan-fitted parametric (smooth; for when the scan noise ≈ the feature size)**
- Joy-Con v3: `fit_joycon.py` — rounded rectangle (length, mean width, 4 corner radii fitted to the scanned outline),
  measured edge profile, stick/buttons as rounded cylinders at scanned centre/diameter/height; meshed from a smooth
  implicit field with marching cubes at 0.2 mm. All parameters in `fit_params.json`.
- Report (b) as *fitted to* the scan, with (a) alongside; the difference is the fitting error.

## 3. Texture
- `TextureMesh ... --global-seam-leveling 0 --local-seam-leveling 0` — with leveling ON the CPU build blacked out
  most of the atlas on these meshes.
- **Move the `*.mask.png` files out of the image folder first**: TextureMesh reads them and blanks the object.
- Optional clean-up: `clean_texture.py` (per-face classes: photo for controls, measured colour for the shell, rail
  colour) — use when powder/streaks would otherwise be baked in.

## 4. Scale and mass
- Best: scale bar in the photos. Fallbacks used so far: pencil 6.35 mm across flats (standard No. 2), Joy-Con 102 mm
  length (Nintendo spec). Always validate with a *different* dimension (Joy-Con width 36.4–37.0 vs 35.9 spec).
- Mass: weigh it. Estimates used: pencil 6 g (±1 g), Joy-Con 49 g (spec).

## 5. Simulation assets
```
python3 tools/scan_to_sim.py export/obj.obj --mass-g M --longest-cm L --name NAME --out objects/NAME [--pose k]
```
Prints candidate resting poses — pick the physically right one (Joy-Con: back-down). Outputs MuJoCo XML, URDF,
textured visual mesh, convex-decomposition collision, drop test.

Isaac Sim notes (6.1): USD camera default near clip is 1 m (set `clipping_range` 0.01–1000); PhysX convex hulls are
capped at 64 vertices (`make_variants.py` caps them itself so the result is reproducible); `isaac_pelt.py
--subframes 2` (16 was suspected of the "no movement" issue).

## 6. Variants and benchmarks
```
python3 tools/make_variants.py objects/book_scan --out variants/book_scan --faces 20 5 1 --tex 2048 512 128
MUJOCO_GL=egl python3 benchmarks/mujoco_bench.py variants/book_scan --object objects/book_scan
sbatch slurm/isaac_bench.sbatch          # Isaac Lab, 24 GB GPU, 25 envs, physics-only and tiled camera
```
See docs/BENCHMARKS.md.

## Object inventory
| Object | Source | Accuracy notes |
|---|---|---|
| book | box primitive from measurements + cover photos | exact box, 380 g |
| book_scan | RealityScan of the real book, table patch removed, bottom closed flat | 7 % of surface synthetic |
| baseball | NCAA spec + raised seam, COR 0.55 | spec |
| football | scan, floor removed, underside from surface of revolution | 454 g placeholder mass |
| pencil | COLMAP+OpenMVS, loft solid | scale from 6.35 mm standard; width ±1 mm; underside flat; 6 g est. |
| joycon_v2 | COLMAP+OpenMVS, traced height field | width 37.0 vs 35.9 spec; back at spec thickness |
| joycon_v3 | scan-fitted parametric | width 34.9 vs 35.9; smooth; see fit_params.json |
