# Drawer twin (RoboSimStudio)

A kitchenette base cabinet and its top drawer as an articulated object, validated against two handheld clips.
**Read [REPORT.md](REPORT.md)** for the model, what was measured, what was assumed, and how it was checked.

These files lived in a RoboSimStudio checkout at `examples/live/twins/drawer/`; copy them back there to run them
(Oscar install notes: [docs/OSCAR.md](../../docs/OSCAR.md#robosimstudio)).

| File | What |
|---|---|
| `build_drawer_usd.py` | writes `assets/drawer.usda` (+ `drawer_massprops.json`); every dimension is a parameter with its source |
| `scene.py` | the studio scene: drawer, slide damping/friction, routines `replay_a`, `replay_b`, `release_test` |
| `ref/trajectory.json` | the drawer's opening read off each clip every 0.5 s (fraction of travel, ±10 %) |
| `run/fit_joint.py`, `run/fit_joint.json` | clip replay, damping × friction sweep, limit stiffness checks |
| `run/headless_check.py` | parts/joints/masses as authored, settling at rest, rail at half the opening |
| `run/*.png`, `run/*.json` | trajectory comparison, release coast test, replay logs |
| `page.sbatch`, `videos.sbatch` | live page / sim-vs-real videos on an Oscar GPU node |

The reference photos and clips are not in the repo; the drawer's photo textures used by the Isaac version are in
[`../drawer/textures/`](../drawer/textures). The Isaac/PhysX version of this asset: [`../drawer/`](../drawer),
[docs/ARTICULATED.md](../../docs/ARTICULATED.md).
