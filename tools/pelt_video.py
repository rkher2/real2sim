#!/usr/bin/env python3
"""
pelt_video.py - record a video of an object being pelted with spheres in MuJoCo.

Usage:
    python3 pelt_video.py ../objects/book
    python3 pelt_video.py ../objects/book --n-spheres 60 --duration 10 --out pelted.mp4
    python3 pelt_video.py ../objects/book --spread-deg 40     # all throws from one side

Works with any object folder made by make_box_object.py or scan_to_sim.py
(the folder must contain <name>.xml, where <name> is the folder name, or pass --name).

Install once (inside your simenv):
    pip install mujoco imageio imageio-ffmpeg
"""

import argparse
from pathlib import Path

import numpy as np
import mujoco


def build_scene(obj_dir, name, n, radius, mass, timestep=0.001):
    spheres = []
    for i in range(n):
        spheres.append(f'''    <body name="ball{i}" pos="0 0 -1" gravcomp="1">
      <freejoint/>
      <geom name="ball{i}" type="sphere" size="{radius}" mass="{mass}" material="ball{i % 6}"
            contype="0" conaffinity="0" condim="6" friction="0.6 0.005 0.001" solref="0.004 0.6"/>
    </body>''')
    colors = ["0.90 0.25 0.20", "0.95 0.65 0.15", "0.25 0.55 0.90",
              "0.55 0.30 0.80", "0.20 0.70 0.45", "0.95 0.95 0.95"]
    mats = "\n".join(f'    <material name="ball{i}" rgba="{c} 1" specular="0.4" shininess="0.6"/>'
                     for i, c in enumerate(colors))
    xml = f'''<mujoco model="{name}_pelting">
  <include file="{name}.xml"/>
  <option timestep="{timestep}"/>
  <visual>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.35 0.35 0.35"/>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.80" rgb2="0.72 0.72 0.70"
             width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="40 40"/>
{mats}
  </asset>
  <worldbody>
    <light pos="0.4 -0.4 2" dir="-0.2 0.2 -1" castshadow="true"/>
    <geom name="floor" type="plane" size="8 8 0.05" material="grid"/>
{chr(10).join(spheres)}
  </worldbody>
</mujoco>
'''
    path = obj_dir / "_pelt_scene.xml"      # must sit next to <name>.xml so mesh paths resolve
    path.write_text(xml)
    return path


def main():
    p = argparse.ArgumentParser(description="Pelt an object with spheres and record a video.")
    p.add_argument("object_dir", help="Folder containing the object's <name>.xml")
    p.add_argument("--name", default=None, help="Object name (default: folder name)")
    p.add_argument("--out", default=None, help="Output video (default: <object>_pelted.mp4)")
    p.add_argument("--n-spheres", type=int, default=40)
    p.add_argument("--duration", type=float, default=8.0, help="Seconds of video")
    p.add_argument("--radius-cm", type=float, default=2.0)
    p.add_argument("--sphere-mass-g", type=float, default=100.0)
    p.add_argument("--flight-time", type=float, default=0.22,
                   help="Seconds each sphere takes to reach the object (smaller = faster throws)")
    p.add_argument("--spread-deg", type=float, default=360,
                   help="Spread of throw directions: 360 = from all sides, e.g. 40 = from one side")
    p.add_argument("--timestep", type=float, default=None,
                   help="Physics timestep (default 0.001; balls made by make_ball_object.py "
                        "need the one they were calibrated for, read automatically)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import imageio

    obj_dir = Path(args.object_dir).expanduser().resolve()
    name = args.name or obj_dir.name
    if not (obj_dir / f"{name}.xml").exists():
        raise SystemExit(f"Can't find {obj_dir / (name + '.xml')}. Pass --name if it differs.")
    out = Path(args.out or f"{name}_pelted.mp4").expanduser().resolve()

    ts = args.timestep
    if ts is None:                              # use the object's own scene timestep if it sets one
        import re
        m = re.search(r'<option timestep="([0-9.eE-]+)"', (obj_dir / "scene.xml").read_text()) \
            if (obj_dir / "scene.xml").exists() else None
        ts = float(m.group(1)) if m else 0.001
    print(f"Physics timestep: {ts} s")
    scene = build_scene(obj_dir, name, args.n_spheres, args.radius_cm / 100,
                        args.sphere_mass_g / 1000, timestep=ts)
    try:
        model = mujoco.MjModel.from_xml_path(str(scene))
    finally:
        scene.unlink(missing_ok=True)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)

    obj_body = model.body(name).id
    balls = [(model.body(f"ball{i}").id, model.geom(f"ball{i}").id,
              model.jnt_qposadr[model.body(f"ball{i}").jntadr[0]],
              model.jnt_dofadr[model.body(f"ball{i}").jntadr[0]]) for i in range(args.n_spheres)]

    # Launch schedule: let the object settle for 0.7 s, then throw evenly until 1.5 s before the end
    first, last = 0.7, max(args.duration - 1.5, 0.8)
    launch_times = np.linspace(first, last, args.n_spheres)
    g = model.opt.gravity

    def launch(i):
        bid, gid, qadr, dadr = balls[i]
        target = data.xipos[obj_body] + rng.normal(0, 0.02, 3)
        az = np.radians(-45 + rng.uniform(-args.spread_deg / 2, args.spread_deg / 2))
        dist = rng.uniform(0.55, 0.85)
        start = target + np.array([dist * np.cos(az), dist * np.sin(az), rng.uniform(0.0, 0.12)])
        T = args.flight_time * rng.uniform(0.85, 1.15)
        vel = (target - start) / T - 0.5 * g * T          # ballistic aim, accounts for gravity
        data.qpos[qadr:qadr + 3] = start
        data.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
        data.qvel[dadr:dadr + 3] = vel
        data.qvel[dadr + 3:dadr + 6] = 0
        model.geom_contype[gid] = 1
        model.geom_conaffinity[gid] = 1
        model.body_contype[bid] = 1          # per-body summary MuJoCo uses to pre-filter contacts
        model.body_conaffinity[bid] = 1
        model.body_gravcomp[bid] = 0

    renderer = mujoco.Renderer(model, args.height, args.width)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation = 1.0, -28
    steps_per_frame = max(1, round(1 / (args.fps * model.opt.timestep)))
    n_frames = int(args.duration * args.fps)

    writer = imageio.get_writer(str(out), fps=args.fps, codec="libx264", quality=8,
                                macro_block_size=8)
    nxt = 0
    settled_pos, settled_quat = None, None
    for f in range(n_frames):
        for _ in range(steps_per_frame):
            if settled_pos is None and data.time >= first:
                settled_pos = data.xipos[obj_body].copy()
                settled_quat = data.xquat[obj_body].copy()
            while nxt < len(launch_times) and data.time >= launch_times[nxt]:
                launch(nxt)
                nxt += 1
            mujoco.mj_step(model, data)
        cam.lookat[:] = 0.8 * cam.lookat + 0.2 * data.xipos[obj_body] if f else data.xipos[obj_body]
        cam.azimuth = 135 + 25 * f / n_frames                # slow orbit
        renderer.update_scene(data, cam)
        writer.append_data(renderer.render())
    writer.close()

    moved = np.linalg.norm(data.xipos[obj_body][:2] - settled_pos[:2])
    dot = abs(float(np.dot(data.xquat[obj_body], settled_quat)))
    turned = np.degrees(2 * np.arccos(min(1.0, dot)))
    print(f"Wrote {out} ({args.duration:.0f} s, {args.n_spheres} spheres). Object was knocked "
          f"{moved * 100:.1f} cm and turned {turned:.0f} degrees from its resting pose.")


if __name__ == "__main__":
    main()
