# Baseball scan (video → mesh)

Intermediate outputs of [`pipelines/video2mesh`](../../pipelines/video2mesh) for the baseball; the method and the full
results table are in [docs/VIDEO2MESH.md](../../docs/VIDEO2MESH.md). The sim model is
[`objects/baseball_scan/`](../../objects/baseball_scan).

| File | What |
|---|---|
| `clip_a/`, `clip_b/` `frames.json` | kept frames per clip, with video time and sharpness (clip A: top side, B: turned over) |
| `clip_*/poses.json` | COLMAP registration stats per clip |
| `clip_*/masks.json` | SAM 2 mask area per frame, frames touching the border, odd frames |
| `clicks.json` | the frame-0 clicks that prompted SAM 2 |
| `report.json` | stage 5: sphere fits, registration of B onto A, coverage, seam height vs noise, final size |
| `align_check.png` | seam + print markers of both clips after registration (they should coincide) |

Raw videos, frames and the 2DGS training outputs are not in the repo (size; they stay on Oscar).
Scale and mass are the regulation spec (73.8 mm, 145.5 g), not measured.
