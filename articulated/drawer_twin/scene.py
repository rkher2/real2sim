# SPDX-License-Identifier: Apache-2.0
"""drawer: a real-to-sim twin of a kitchenette base cabinet's top drawer (ref/clip_a.mov, ref/clip_b.mov,
ref/photos/). The method: examples/live/AGENTS.md; what was measured and assumed: REPORT.md.

Links: cabinet (root) -> drawer (prismatic "drawer", +X out of the face, 0..0.533 m)
                      -> rail   (prismatic "rail", mimics drawer x 0.5: the slides' intermediate members)
The asset is written by build_drawer_usd.py into assets/drawer.usda.

On the page: click the drawer (its front, box or pull) and drag the handle out and back. The studio's
handle is a spring on the drawer body, so the drawer moves only as its joint lets it.
Routines: `replay_a` / `replay_b` pull the drawer through the opening profile read off each clip
(ref/trajectory.json) with the same spring handle the page's drag uses; `release_test` pulls the
drawer out at 0.4 m/s and lets go mid-stroke, to show what the slides' friction and damping do alone.
"""

import json
from pathlib import Path

import numpy as np

import robosimstudio as rss

HERE = Path(__file__).resolve().parent

# The joint's dynamics (REPORT.md: what the clips settle and what they cannot):
DRAWER_DAMPING = 2.0      # N s/m, viscous drag of the ball-bearing slides
DRAWER_FRICTION = 1.0     # N, the slides' rolling resistance (about 0.02 x the drawer's weight)

scene = rss.Scene(cell="void", name="drawer", physics=rss.MUJOCO_500HZ)
scene.add(
    rss.articulated(
        name="cabinet",
        asset=str(HERE / "assets" / "drawer.usda"),
        at=(0.0, 0.0, 0.0005),
        fixed_base=False,  # free-standing on the floor, so the studio lets you grab the drawer (REPORT.md)
        joints=(rss.JointSpec(name="drawer", q=0.0, damping=DRAWER_DAMPING, friction=DRAWER_FRICTION),),
    )
)

# Filming camera: in front of the cabinet and off to the right, about head height, looking down at the drawer front
# (asset frame: origin on the floor under the middle of the carcass face, +X out of the face, Z up).
scene.add(rss.CameraSpec(name="front", width=960, height=720, fov_y=50.0,
                         eye=(1.55, -0.95, 1.50), look_at=(0.22, 0.0, 0.70), up=(0.0, 0.0, 1.0)))

_traj_file = HERE / "ref" / "trajectory.json"
TRAJ = json.loads(_traj_file.read_text()) if _traj_file.exists() else {}


def _parts(sim):
    h = sim.handles.objects["cabinet"]
    return h, int(h.parts["drawer"]), h.joint("drawer")


def drawer_q(sim) -> float:
    """The drawer's opening in metres, read off where the cabinet and drawer bodies are."""
    _, _, joint = _parts(sim)
    return float(joint.coordinate_from_bodies(sim.pipeline.state_0.body_q.numpy()))


def _axis(body_pose) -> np.ndarray:
    """The cabinet's +X (the drawer joint's axis) in the world."""
    x, y, z, w = (float(v) for v in body_pose[3:7])
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])


def follow(sim, times, qs, *, settle=0.5, stiffness=400.0, release=True):
    """Pull the drawer through q(t) by a spring handle on the drawer body (the studio's ObjectDragger).

    One yield per control step. Leaves (t, q_target, q_sim, spring force along the axis) in sim.follow_log."""
    from robosimstudio.core.draggers import ObjectDragger

    handle, body, _ = _parts(sim)
    drag = ObjectDragger(sim.model, lin_stiffness=stiffness, ang_stiffness=8.0, damping_ratio=1.0)
    sim.pipeline.hooks.rigid_force.append(drag.apply)
    sim.pipeline.invalidate_graph()
    body_q = sim.pipeline.state_0.body_q.numpy()
    pose0 = np.asarray(body_q[body], dtype=np.float64)
    axis = _axis(body_q[handle.body])
    q0 = drawer_q(sim)
    drag.attach(body, pose0[:3], pose0[3:7])
    dt = 1.0 / float(getattr(sim, "control_hz", 50.0))
    times, qs = np.asarray(times, float), np.asarray(qs, float)
    # a hand moves smoothly: a monotone cubic through the keyframes, not straight lines with corners
    from scipy.interpolate import PchipInterpolator

    path = PchipInterpolator(times, qs, extrapolate=False) if len(times) > 2 else (lambda u: np.interp(u, times, qs))
    log, t = [], 0.0
    while t <= float(times[-1]) + settle:
        qt = float(path(min(t, float(times[-1]))))
        target = pose0[:3] + axis * (qt - q0)
        drag.set_target(target, pose0[3:7])
        yield
        t += dt
        p = sim.pipeline.state_0.body_q.numpy()[body][:3]
        log.append((round(t, 4), qt, drawer_q(sim), float(stiffness * np.dot(target - p, axis))))
    if release:
        drag.detach()
    sim.follow_log = log


def _replay(clip):
    def routine(sim):
        yield from follow(sim, TRAJ[clip]["t"], TRAJ[clip]["q"])

    return routine


def release_test(sim):
    """Pull out to 0.24 m at 0.4 m/s, let go while moving, and watch it coast to a stop."""
    yield from follow(sim, [0.0, 0.6], [0.0, 0.24], settle=0.0)
    coast = []
    for i in range(150):
        yield
        coast.append((round((i + 1) / 50.0, 3), drawer_q(sim)))
    sim.coast_log = coast


def _stepped(fn):
    """The page does not step a routine that drives the scene itself: step one control step per yield here.
    (headless_check.py / fit_joint.py call follow/release_test directly and step them themselves.)"""
    def routine(sim):
        for _ in fn(sim):
            sim.run(1)
            yield
    routine.__doc__ = fn.__doc__
    return routine


routines = {"release_test": _stepped(release_test)}
routines.update({f"replay_{c[-1]}": _stepped(_replay(c)) for c in TRAJ})
