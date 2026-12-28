# Articulated objects: the kitchenette drawer

A real cabinet drawer, rebuilt twice:

1. **[`articulated/drawer_twin/`](../articulated/drawer_twin)**: the measured twin, built and validated in
   [RoboSimStudio](https://github.com/robosimstudio/robosimstudio) (MuJoCo through Newton, 500 Hz) against two handheld
   clips of the drawer being pulled open and pushed shut. Full write-up: [`drawer_twin/REPORT.md`](../articulated/drawer_twin/REPORT.md).
2. **[`articulated/drawer/`](../articulated/drawer)**: the same physical model packaged for Isaac Sim / PhysX at scale
   (instanced, photo-textured visuals over box colliders), plus a 1,024-env benchmark against Isaac's own drawer asset.

## 1. The twin (RoboSimStudio)

| Link | Joint | Range | Mass |
|---|---|---|---|
| `cabinet` | root | – | 56.7 kg |
| `drawer` | prismatic, +X out of the cabinet face | 0 – 533 mm | 5.69 kg |
| `rail` (intermediate slide members) | prismatic, mimics drawer × 0.5 | 0 – 266.5 mm | 0.70 kg |

- 25 box panels, each both drawn and colliding; mass, centre of mass and inertia computed from panel volumes and
  material densities (`build_drawer_usd.py`, numbers in `assets/drawer_massprops.json`).
- Slide damping 2 N·s/m, friction 1 N (`scene.py`).
- Validation: each clip's opening profile replayed through the studio's spring handle: RMS 8.4 / 8.7 mm against a
  reading uncertainty of ±53 mm; stops overrun 0.6 mm under a 270 N shove.
- **Assumed, not measured:** overall scale (from a 128 mm centre-to-centre pull; a 160 mm pull would make everything
  25 % larger), 533 mm travel (21" slides), masses (densities), damping and friction (the clips cannot separate them).
  One tape measurement of the drawer front's width fixes the scale: pass it as a JSON override to
  `build_drawer_usd.py` / `build_drawer_isaac.py --overrides '{"front_w": 0.53}'`.

Running it needs a RoboSimStudio checkout (`examples/live/twins/drawer/` is where these files lived). Oscar-specific
install notes are in [OSCAR.md](OSCAR.md#robosimstudio).

## 2. Isaac / PhysX version

`articulated/drawer/build_drawer_isaac.py` imports the twin's builder (same panels, same masses, same joints) and only
changes packaging. Run with any Python that has `pxr` (usd-core), `trimesh`, `numpy`:

```bash
python articulated/drawer/make_textures.py <photos dir> articulated/drawer/textures   # needs the reference photos
python articulated/drawer/build_drawer_isaac.py --out articulated/drawer/usd          # textures are in the repo
```

| Variant | Collision | Visual | Visual triangles | Instanced |
|---|---|---|---|---|
| `boxes` | 25 box primitives | the same boxes, flat colours (the twin as-is) | – | no |
| `real_hi` | the same 25 boxes, render-invisible | one merged mesh per body × material; 2 mm rounded panel edges, 48-sided bar pulls, photo textures 2048 px | 7,260 | yes |
| `real_lo` | the same 25 boxes | sharp boxes, 8-sided pulls, textures 512 px | 380 | yes |

- Physics is identical across variants by construction, so throughput differences are packaging/visual cost only.
- **Instanced** = each body's `visuals` and `collisions` are references into `drawer_<variant>_proto.usda`, marked
  instanceable: the layout of Isaac's own `*_instanceable.usd` assets, so 1k clones share one copy of the meshes.
- **Textures** (`articulated/drawer/textures/`): flat patches cropped from the reference photos (laminate: drawer
  front; maple: drawer bottom), shading divided out, mirrored-repeat. Grain scale is life size to about ±15 %
  (from the same 128 mm pull assumption). Texture paths in the USD are relative, so the asset works from a clone.
- **PhysX differences from the twin:** the half-speed rail uses `PhysxMimicJointAPI:transX` with gearing −0.5
  (PhysX's constraint is q + gearing·q_ref + offset = 0) instead of Newton's mimic; MuJoCo soft-limit attributes are
  dropped; the articulation root sits on the `cabinet` body (Isaac Lab 2.3's `fix_root_link` needs a rigid body there).

## 3. Isaac's reference asset: Sektion cabinet

The only drawer asset in Isaac Sim 5.1's Nucleus library (`Isaac/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd`,
used by Isaac Lab's cabinet-opening task). Inspected with `benchmarks/articulated_probe.py`:

| | Sektion (Isaac) | ours `real_hi` | ours `boxes` |
|---|---|---|---|
| Bodies | 9 (carcass, 2 drawers, 2 doors, 4 handles) | 3 | 3 |
| Moving joints | 2 prismatic drawers (0–0.40 m), 2 revolute doors | 1 prismatic drawer (0–0.533 m) + mimic rail | same |
| Colliders | 21 convex-hull meshes (1,646 triangles) | 25 box primitives | 25 box primitives |
| Visual triangles | 3,096, untextured | 7,260, photo-textured | 0 (cubes) |
| Drawer mass | 5.18 kg | 5.69 kg (+0.70 kg rail) | same |
| Bounding box | 0.67 × 0.76 × 0.79 m | 0.66 × 0.60 × 0.91 m | same |

## 4. Benchmark: 1,024 drawers, bouncing balls, open/shut

`benchmarks/isaac_drawer_bench.py` (Isaac Lab 2.3.2 / Isaac Sim 5.1, `slurm/isaaclab232_env.sh`):

- One cabinet per env, root fixed; its drawer is driven by a joint position target sweeping 5 % → 95 % of travel and
  back (raised cosine, 4 s period, random phase per env).
- **Same controller for every asset:** PD gains from the drawer's own mass for a 3 Hz, ζ = 0.7 closed loop.
- 4 balls per env (regulation baseball: r 36.9 mm, 145 g, restitution 0.55 with `max` combine), each dropped from
  0.35 m above the drawer and re-dropped every 2 s, staggered. Balls left in the drawer are carried and squeezed
  when it shuts: a stability test as well as a load. `--ball-usd` swaps in the scanned baseball.
- 240 Hz physics, 4 substeps per env step; timed steps after warm-up, then an untimed pass for the physical checks.
- Reported: env-steps/s, real-time factor, scene build time, GPU memory, drawer tracking RMS (fraction of travel),
  worst joint-limit overrun, mimic error, balls below the floor (tunnelling), balls flung > 20 m/s, NaNs.
- `--camera` adds one tiled camera (one tile per env) to measure render cost.

**Status (Dec 9 2026):** smoke test at 16 envs. Sektion runs clean (560 env-steps/s at 16 envs, tracking RMS 3.3 % of
travel, no overrun/tunnelling/NaN). Our variants failed on the articulation-root placement (fixed since; rerun
pending). The 1,024-env runs and results table will be added to [BENCHMARKS.md](BENCHMARKS.md).
