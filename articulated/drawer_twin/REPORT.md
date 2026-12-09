# drawer

A kitchenette base cabinet and its top drawer, rebuilt as an articulated object in RoboSimStudio
(MuJoCo through Newton, `rss.MUJOCO_500HZ`), from 14 photos (`ref/photos/`) and two handheld clips
(`ref/clip_a.mov`, `ref/clip_b.mov`: the drawer pulled open and pushed shut twice each).

## The model

| Link | Parent | Joint | Axis | Limits | Mass | COM (link frame) | Principal inertia (kg m²) |
|---|---|---|---|---|---|---|---|
| `cabinet` | world (free, standing on the floor) | - | - | - | 56.7 kg | (-0.276, 0.001, 0.641) | 4.54, 7.17, 7.40 |
| `drawer` | `cabinet` | prismatic `drawer` | +X, out of the face, through the drawer's centreline | 0 .. 0.533 m | 5.69 kg | (-0.194, 0, 0.077) | 0.195, 0.246, 0.417 |
| `rail` | `cabinet` | prismatic `rail`, = 0.5 x `drawer` (mimic -> MuJoCo equality) | +X | 0 .. 0.2665 m | 0.70 kg | (-0.267, 0, 0.773) | 0.017, 0.043, 0.059 |

- **Hierarchy.** Three-member full-extension ball-bearing slides (IMG_7260, IMG_7266): the outer member
  is screwed to the carcass, the inner to the drawer box, and the intermediate member travels half the
  drawer's distance. The intermediate pair is its own link (`rail`), held at half the drawer's opening by
  a mimic constraint, so the drawer's coordinate is the opening itself.
- **Joint origin.** The drawer joint's frame sits at the back face of the closed drawer front, on the
  cabinet face, at the front's bottom edge (z = 0.685 m); the asset origin is the floor under the middle
  of the carcass face.
- **Axis.** Horizontal, normal to the cabinet face: in both clips the drawer translates with no tilt,
  sag or yaw at any opening, which rules out a hinge or a compliant slide.
- **Limits.** Closed: the front's back face on the carcass face. Open: full extension, the box's back at
  the carcass face (IMG_7260/7266), i.e. the slide length, 533 mm. The stops are stiff: a 270 N shove
  past full extension overruns by 0.6 mm, and pushing shut stops at -0.4 mm (`run/fit_joint.json`,
  `limits`).
- **Geometry.** Every visible panel is a box that is both drawn and collides: the drawer's front,
  four box walls and bottom, the slide members, and the bar pull (bar + two posts, 30 mm stand-off, so
  a gripper can hook it); the carcass sides, back, floor, deck, top rail, toe kick, counter and the door
  below. The drawer cavity is open, so the box really slides in and out of it. The drawer and rail do
  not collide with their own cabinet (the slides carry them); they collide with everything else.
- **Mass properties.** From the panels' volumes and densities (maple box 705 kg/m³, laminated
  particleboard front 700, carcass 650, counter 2000; steel slide members 0.35 kg each, pull 0.15 kg),
  summed with the parallel-axis theorem and authored on each link with `UsdPhysics.MassAPI`
  (`build_drawer_usd.py`, the full numbers in `assets/drawer_massprops.json`); the import reads them back
  unchanged.
- **Dynamics.** Slide damping 2 N s/m and friction (MuJoCo frictionloss) 1 N, set in `scene.py` with
  `rss.JointSpec`.

## Readings judged

- `run/trajectory_compare.png`, `run/fit_joint.json`: each clip's opening profile replayed by pulling
  the drawer body with the studio's own spring handle (`ObjectDragger`, 20 kN/m, the same mechanism the
  page's drag uses, never a pose write). Simulated vs observed: clip_a RMS 8.4 mm (max 18.5), clip_b
  RMS 8.7 mm (max 23.3), against a reading uncertainty of ±53 mm. The drawer stays in [0, 0.533] m
  throughout. The force a hand needs for that motion is 14 N peak (clip_a) and 20 N peak (clip_b),
  4-5 N typical: what an empty drawer on ball-bearing slides takes.
- `run/fit_joint.json`, sweep: damping 0.5-20 N s/m by friction 0.3-3 N. The replay matches equally
  well for all of them (RMS 8.4-8.8 mm), and the hand force moves only from 13 to 28 N peak. What does
  change is how far the drawer coasts when let go at 0.4 m/s: 383, 284, 146, 119, 51 mm
  (`run/release_coast.png`).
- `run/headless_check.py`: the built scene's parts and joints, masses as authored, 0.5 mm of settling
  over 3 s at rest, and the rail at exactly half the drawer's opening.

## What still differs from the reference

- Only the one cabinet bay is modelled. The run of cabinets, the neighbouring drawer, the wall and the
  room are not there, and the cabinet stands free on the floor instead of being fixed to its
  neighbours and the wall (below).
- Appearance: flat colours close to the clip's (pale wood-grain laminate, maple box, steel slides,
  black counter). There are no textures, and nothing was compared through a calibrated camera.
- The door below the drawer is a fixed part of the carcass. Its hinges are never shown moving.

## Shortcuts and departures from the reference

- **Free-standing cabinet.** The studio only lets you grab things that are not fixed to the world, and
  a fixed-base articulated object is marked static, so its drawer could not be dragged on the page. The
  cabinet therefore stands on the floor as a free 56.7 kg body. Nothing measurable moves it under a
  drawer pull (the 3 s rest reads 0.5 mm, its settle onto the floor). To bolt it down for a robot task,
  set `fixed_base=True`.
- **No camera calibration or clean plate.** Both clips are handheld and moving, so there is no fixed
  camera to calibrate a plate for, and the clip's own pixels are not used as a background. The
  opening profile was read off the clips by eye every 0.5 s, as a fraction of full travel (±10%,
  `ref/trajectory.json`), not tracked.
- **No robot routine.** The person asked for the object and for validating it by hand. The routines are
  `replay_a`, `replay_b` and `release_test`, all through the studio's spring handle.
- The importer's default joint-limit stiffness (1e4 N/m) let a hard pull overrun the stop by 44 mm, so
  the limits carry a raw MuJoCo `solreflimit` of (5 ms, 1.0).

## Assumptions

- **Scale.** Not measured. The bar pull was taken to be a standard 128 mm centre-to-centre pull, which
  makes the front 530 x 188 mm. That is consistent with the ~505 mm opening and with a 34.5"/24" base
  cabinet. If the pull is 160 mm c-c, everything is 25% larger. **One tape-measure reading (the
  front's width, or the travel) fixes it:** pass it to `build_drawer_usd.py` as JSON overrides.
- **Travel.** Taken as 533 mm, a 21" slide, the length for a 24"-deep cabinet. The photos show full
  extension (box back at the face) but cannot tell 508/533/559 mm slides apart without scale.
- **Damping and friction (2 N s/m, 1 N).** The clips cannot settle these: the hand never leaves the
  pull while the drawer moves, so every value in the sweep reproduces them equally well. The values are
  typical of ball-bearing slides (rolling resistance about 0.02 x the drawer's weight). To fit them:
  flick the drawer open from half-way and film how far it coasts, or pull it with a luggage scale.
  Then compare against `run/release_coast.png`.
- **Masses.** From standard densities and 1/2" solid-maple box construction, not weighed. Weighing
  the drawer (it lifts off its slides) would replace 5.69 kg.
- No soft-close or detent: nothing in the clips shows the drawer being pulled shut over the last
  centimetres.

## Files

`build_drawer_usd.py` -> `assets/drawer.usda` (+ `assets/drawer_massprops.json`); `scene.py` (the
live page's scene and routines); `ref/` (clips, photos as JPEG, frame sheets, `trajectory.json`);
`run/fit_joint.py` (replay, sweep, limits); `run/headless_check.py`; `page.sbatch` (the page on a GPU
node).
