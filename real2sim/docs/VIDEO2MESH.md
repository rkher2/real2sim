# Video → sim-ready mesh (2DGS + SAM 2 + COLMAP)

A second scanning route next to the photo route in [WORKFLOW.md](WORKFLOW.md): one or more phone **videos** of an
object on a table → frames → camera poses → object masks → a 2D Gaussian Splatting surface → a cleaned, scaled,
textured mesh → simulation assets (MuJoCo XML + URDF, convex-decomposition collisions, LOD variants).

Code: [`pipelines/video2mesh/`](../pipelines/video2mesh). First object done this way: the baseball
([`scans/baseball/`](../scans/baseball), sim model [`objects/baseball_scan/`](../objects/baseball_scan)).

```
video(s) ─ s1_frames.py ─ s2_poses.py ─ s3_masks.py ─ s4_2dgs.sbatch ─ s5_ball_merge.py ─ scan_to_sim.py ─ make_variants.py
            frames         COLMAP          SAM 2         2DGS + TSDF      merge/clean/scale   MuJoCo/URDF/CoACD   LODs
            (CPU)          (CPU)           (GPU)         (GPU)            (CPU)               (CPU)               (CPU)
```

## Stages

| # | Script | Job | What it does | Check before moving on |
|---|---|---|---|---|
| 0 | `env_install.sbatch` | GPU, once | uv venv with torch 2.7.1/cu128, pycolmap, open3d, SAM 2 (+ `sam2.1_hiera_large` checkpoint), 2DGS + its CUDA rasteriser, CoACD, MuJoCo | prints `cuda ok: True` |
| 1 | `s1_frames.py` | CPU (`s12_cpu.sbatch`) | ffmpeg at `--fps` (3), drops the blurriest `--drop` fraction (Laplacian variance), renumbers `00000.jpg…` for SAM 2 | `frames.json` |
| 2 | `s2_poses.py` | CPU (same job) | pycolmap SIFT (≤3000), one OPENCV camera, sequential+exhaustive matching, mapping on **unmasked** frames (the table texture is what makes the poses), undistort into the 2DGS `data/` layout | `poses.json`: ≥95 % registered, reprojection < 1.5 px |
| 3 | `s3_masks.py` | GPU (`s3_masks.sbatch`) | SAM 2 video predictor from positive/negative clicks on frame 0 (`clicks.json`), propagated through the clip; writes RGBA frames with **white** RGB background (2DGS reads alpha but does not apply it, so `-w` needs white pixels) | `mask_check.jpg`: outline tight on the object in every sampled frame |
| 4 | `s4_2dgs.sbatch` | GPU | 2DGS 30k iterations on the masked frames, then TSDF meshing at two voxel sizes (`mesh_1024`, `mesh_2048`) | `fuse_post.ply` is one blob, no table |
| 5 | `s5_ball_merge.py` | CPU (`s56_cpu.sbatch`) | Round objects scanned as two clips (top, then flipped): sphere fit per clip → unit frame with z = up from the table plane → drop the cap around the table contact → rotation of clip B onto A from the seam/print colour markers (30k-rotation SO(3) search, then coloured ICP) → Poisson merge → scale to the spec diameter → decimate to 200k faces, xatlas UVs, 4096 px texture | `merge/report.json`, `merge/align_check.png` (markers of both clips must coincide) |
| 6 | `tools/scan_to_sim.py`, `tools/make_variants.py` | CPU (same job) | MuJoCo XML + URDF, CoACD convex pieces, mass properties, drop test; then visual LODs (20k/5k/1k faces × 2048/512/128 px) and collision variants | drop test passes; sizes match the reference |

Run (Oscar; all paths are the author's scratch, change the variables at the top of each script):
```bash
sbatch pipelines/video2mesh/env_install.sbatch                      # once
sbatch pipelines/video2mesh/s12_cpu.sbatch baseball "clip_top.MOV" "clip_flipped.MOV"
#   pick clicks on frame 0 of each clip -> scans/baseball/clicks.json  {"a": {"pos": [[x,y]], "neg": [...]}, "b": ...}
sbatch pipelines/video2mesh/s3_masks.sbatch baseball a b
sbatch pipelines/video2mesh/s4_2dgs.sbatch /oscar/scratch/$USER/scans/baseball/clip_a   # and clip_b
sbatch pipelines/video2mesh/s56_cpu.sbatch baseball 73.8 145.5     # object, diameter mm, mass g
sbatch pipelines/video2mesh/s6_variants.sbatch baseball            # LOD variants only (rerun)
```
Every stage skips work whose output already exists (and exits 0, so the next stage still runs), so a failed job can
simply be resubmitted. `make_variants.py` needs `pymeshlab` (in `env_install.sbatch` since Dec 9).

## Baseball result (Dec 2026)
Inputs: two handheld clips of a standard Ivy League ball on a table (top side, then turned over). No scale reference
in frame, so **scale and mass are the regulation spec (73.8 mm, 145.5 g), unchecked against a caliper/scale.**

| Check | Result | Source |
|---|---|---|
| Poses | clip A 106/120 frames (frames 96–109 off the table), clip B 140/145 | `scans/baseball/clip_*/poses.json` |
| Registration of the flipped clip | seam stitches of both clips coincide; best rotation unique (runner-up 0.7° away); ICP refinement 0.8° | `scans/baseball/align_check.png`, `report.json` |
| Coverage of the sphere | 90 % (gap near the bottom pole) | `report.json` |
| Seam height vs surface noise | 0.93 mm vs 0.50 mm (ratio 1.9): seams are resolved, but only ~2× the noise | `report.json` |
| Size after scaling | 73.8 × 73.5 × 71.0 mm: one axis ~3.8 % short, the under-observed bottom | `scan_to_sim` log |
| Repair | 15 % of the final surface is hole patch; 2,294 floating fragments (3 % of area) dropped | `scan_to_sim` log |
| Volume | 213.9 cm³ (regulation ball ≈ 210 cm³) | `scan_to_sim` log |
| Collision | 28 CoACD convex pieces; drop test settles in 3 s | `objects/baseball_scan/` |

Known issue, not yet explained: the table-plane check (`centre_height_over_radius`) comes out −0.5 / −0.7 instead of
+1, i.e. the fitted sphere centre sits below the detected plane. The "up" direction is still right (the cap removal
and the alignment plot are consistent), but the plane fit or its scale should be checked before trusting the resting
orientation.

**For simulation**, a sphere collider (r = 36.9 mm) with the scan as the visual is the cheap, accurate choice for a
ball; the 28-piece decomposition is kept for comparison.

## Lessons
- Poses come from the **unmasked** frames; masks are only for reconstruction.
- 2DGS ignores the alpha channel when training: background pixels must be painted white and `-w` passed.
- The object moved between clips (it was turned over), so each clip has its own poses and its own scan; they are
  merged in 3-D from the object's own markings, never by shared cameras.
- The scanned mesh is the model. A perfect primitive was rejected for the baseball (the seams matter); a fitted
  parametric model is only worth it when scan noise ≈ feature size, and then ships alongside the raw scan.
