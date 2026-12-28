# Real-to-sim: real objects → MuJoCo and Isaac Sim

Phone photos and videos of real objects → simulation-ready models (MuJoCo XML, URDF, USD) → pelting videos,
throughput benchmarks (scanned vs primitive, collision vs visual cost, decimation, articulated objects at 1k envs).
Built and run on Brown's Oscar cluster.

Every accuracy number in this repo says what it was checked against (spec, caliper, photos, clips) or that it is
unchecked/assumed.

## What's here

| Track | Docs | Code | Status |
|---|---|---|---|
| **Photos → object** (COLMAP + OpenMVS) | [WORKFLOW.md](docs/WORKFLOW.md), [CAPTURE_PROTOCOL.md](docs/CAPTURE_PROTOCOL.md) | `pipelines/photogrammetry/`, `tools/scan_to_sim.py` | pencil, Joy-Con (v2 traced, v3 fitted), book, football |
| **Video → object** (COLMAP + SAM 2 + 2DGS) | [VIDEO2MESH.md](docs/VIDEO2MESH.md) | `pipelines/video2mesh/` | baseball scan done; LOD variants being regenerated |
| **Variants & decimation** | [BENCHMARKS.md](docs/BENCHMARKS.md) | `tools/make_variants.py`, `tools/decimate_meshlab.py` | book_scan done |
| **Throughput benchmarks** (MuJoCo CPU, Isaac PhysX GPU) | [BENCHMARKS.md](docs/BENCHMARKS.md) | `benchmarks/`, `slurm/` | book_scan, 25 envs: done |
| **Articulated: kitchenette drawer** (twin + Isaac asset + 1k-env benchmark vs Isaac's Sektion cabinet) | [ARTICULATED.md](docs/ARTICULATED.md) | `articulated/drawer_twin/`, `articulated/drawer/`, `benchmarks/isaac_drawer_bench.py` | twin validated; Isaac benchmark in progress |
| **Running on Oscar** (containers, venvs, gotchas) | [OSCAR.md](docs/OSCAR.md) | `slurm/`, `*.sbatch` | |
| **Grasp-and-lift policies** (KUKA + HandUMI, PPO) using these objects | [LIFT_POLICY.md](docs/LIFT_POLICY.md), [lift_policy/README.md](lift_policy/README.md) | `lift_policy/` (our additions + checkpoints; base code in a private repo) | cube, Joy-Con, book trained |

## Layout
```
objects/<name>/          MuJoCo <name>.xml + scene.xml, <name>.urdf, meshes/ (visual + convex collision pieces)
variants/<name>/         LOD / texture / collision variants of a scanned object (+ manifest.json)
decimated_meshlab5k/     MeshLab quadric-decimated visual meshes (5k faces) + Hausdorff error manifest
pipelines/photogrammetry COLMAP + OpenMVS scripts per object (pencil, joycon), RUN.md in each
pipelines/video2mesh/    video → frames → poses → SAM 2 masks → 2DGS → merged mesh (sbatch per stage)
scans/baseball/          video2mesh reports for the baseball (registration, coverage, seam check); merge/ = merge report + alignment check (final mesh: objects/baseball_scan/)
lift_policy/             KUKA lift task configs, Oscar scripts, final checkpoints, eval.json, videos
articulated/drawer_twin/ RoboSimStudio drawer twin: builder, scene, clip replay/fit, REPORT.md
articulated/drawer/      Isaac/PhysX drawer variants (boxes / real_hi / real_lo), photo textures, USD
tools/                   scan_to_sim, make_variants, box/ball object makers, MuJoCo & Isaac pelting, USD export
benchmarks/              MuJoCo + Isaac throughput benchmarks, drawer benchmark, asset probe, summariser
slurm/                   Oscar job scripts + container environment helpers
results/                 benchmark summaries and plots
docs/                    everything above, written up
```

## Quick start
```bash
# look at an object (MuJoCo)
python -m mujoco.viewer --mjcf objects/joycon_v3/scene.xml
# pelting video (MuJoCo, any machine)
MUJOCO_GL=egl python3 tools/pelt_video.py objects/pencil --radius-cm 1.0 --sphere-mass-g 5
# variants + MuJoCo benchmark
python3 tools/make_variants.py objects/book_scan --out variants/book_scan --faces 20 5 1 --tex 2048 512 128
MUJOCO_GL=egl python3 benchmarks/mujoco_bench.py variants/book_scan --object objects/book_scan
# Isaac drawer assets (CPU, needs usd-core) and the drawer benchmark (Oscar GPU job)
python articulated/drawer/build_drawer_isaac.py --out articulated/drawer/usd
sbatch slurm/drawer_smoke.sbatch
```

## Objects
| object | how it was made | size | mass | checked against |
|---|---|---|---|---|
| book | box primitive from measurements + cover photos | 20.3 × 13.5 × 2.8 cm | 380 g | – |
| book_scan | RealityScan of the real book | ≈ same | 380 g | unchecked; bottom closed flat (7 % of surface) |
| baseball | NCAA spec primitive, raised seam, COR 0.55 | 73.8 mm | 145.3 g | spec |
| baseball_scan | two videos → 2DGS, merged on the seams | 73.8 × 73.5 × 71.0 mm | 145.5 g (spec) | scale = spec diameter; 15 % of surface patched |
| football | scan + repaired underside | 27.9 cm | 454 g (placeholder) | unchecked |
| pencil | COLMAP + OpenMVS (237 photos) | 170.8 mm | 6 g (est.) | scale from 6.35 mm standard |
| joycon_v2 | COLMAP + OpenMVS (266 photos), traced | 102 × 37.0 × 19.8 mm | 49 g (spec) | width +1.1 mm vs spec |
| joycon_v3 | fitted to the v2 scan, smooth | 101.6 × 34.9 × 18.9 mm | 49 g (spec) | width −1.0 mm vs spec |
| drawer (articulated) | measured twin from photos + 2 clips | 0.66 × 0.60 × 0.91 m cabinet, 533 mm travel | 56.7 / 5.69 / 0.70 kg | clip replay RMS 8–9 mm; scale assumed (128 mm pull) |

## Requirements
Python 3.10+: `mujoco trimesh scipy numpy pillow opencv-python scikit-image pymeshlab xatlas coacd`;
photogrammetry: `pycolmap`, OpenMVS (conda-forge `openmvs`), `pillow-heif`; video2mesh: see
`pipelines/video2mesh/env_install.sbatch` (torch, SAM 2, 2DGS); USD building: `usd-core`;
Isaac: Isaac Lab 2.3.2 / Isaac Sim 5.1 container (drawer), Isaac Lab 3.0-EA / Isaac Sim 6.1 (Nov book-scan runs).

Large files (meshes, textures, images) are stored with Git LFS: `git lfs install` before cloning. Simulation result videos are included
(`lift_policy/media/`, `articulated/drawer_twin/run/*.mp4`); raw phone photos and videos of the objects are not.

No license file yet: until one is added, the default is all rights reserved.
