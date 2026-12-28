#!/usr/bin/env python3
"""
mujoco_bench.py - throughput of scanned vs primitive objects in MuJoCo, 25 envs in a 5x5 grid, being pelted.

Isolates the two costs a scan adds:
  physics:   steps/s with only the COLLISION variant changing (visual geoms are contype=0, physics never sees them)
  rendering: frames/s of 25 per-env cameras with only the VISUAL variant changing (collision fixed to the box)

    MUJOCO_GL=egl python3 mujoco_bench.py ../variants/book_scan --object ../objects/book_scan --out results_mujoco.json
    (add --render-only / --physics-only, --steps, --cam-px)

Every env: the object + N spheres re-launched at it every 0.75 s (deterministic per env). Physics at 240 Hz, 4 substeps
per 'env step' = 60 Hz control, like Isaac Lab's decimation. Reported: physics env-steps/s (= 25 x steps/s),
real-time factor, and render FPS for the 25-camera set. CPU MuJoCo, single thread.
"""
import argparse, json, os, time, xml.etree.ElementTree as ET
import numpy as np, mujoco

GRID, SPACING = 5, 1.0


def inertial(obj_dir, name):
    root = ET.parse(os.path.join(obj_dir, f'{name}.xml')).getroot()
    body = next(b for b in root.iter('body') if b.get('name') == name)
    ine = body.find('inertial'); g = body.find('geom[@friction]')
    return dict(z=float(body.get('pos', '0 0 0.1').split()[2]), inertial=ET.tostring(ine).decode().strip(),
                friction=g.get('friction') if g is not None else '0.5 0.005 0.0001')


def build(vdir, man, col, vis, obj, n_sph, r_sph, m_sph, cam_px):
    C = man['collision'][col]; V = man['visual'][vis]
    assets, geoms_col = [], []
    if C['type'] == 'box':
        T = np.array(C['transform']); q = np.zeros(4); mujoco.mju_mat2Quat(q, T[:3, :3].ravel())
        geoms_col.append(f'<geom type="box" size="{" ".join(f"{e/2:.6f}" for e in C["extents"])}" pos="{" ".join(f"{p:.6f}" for p in T[:3, 3])}" '
                         f'quat="{" ".join(f"{v:.6f}" for v in q)}" friction="{obj["friction"]}" condim="6" group="3"/>')
    else:
        for i, f in enumerate(C['files']):
            assets.append(f'<mesh name="c{i}" file="{os.path.abspath(os.path.join(vdir, f))}"/>')
            geoms_col.append(f'<geom type="mesh" mesh="c{i}" friction="{obj["friction"]}" condim="6" group="3"/>')
    assets.append(f'<mesh name="vis" file="{os.path.abspath(os.path.join(vdir, V["file"]))}"/>')
    if V.get('texture'):
        assets.append(f'<texture name="t" type="2d" file="{os.path.abspath(os.path.join(vdir, V["texture"]))}"/><material name="m" texture="t"/>')
    else:
        assets.append('<material name="m" rgba=".75 .7 .6 1"/>')
    world = []
    for e in range(GRID * GRID):
        ox, oy = (e % GRID - (GRID - 1) / 2) * SPACING, (e // GRID - (GRID - 1) / 2) * SPACING
        world.append(f'<body name="obj{e}" pos="{ox} {oy} {obj["z"]}"><freejoint/>{obj["inertial"]}'
                     f'<geom type="mesh" mesh="vis" material="m" contype="0" conaffinity="0" group="2"/>{"".join(geoms_col)}</body>')
        for s in range(n_sph):
            world.append(f'<body name="s{e}_{s}" pos="{ox} {oy + 0.6 + 0.1 * s} 0.3"><freejoint/>'
                         f'<geom type="sphere" size="{r_sph}" mass="{m_sph}" rgba=".9 .3 .2 1"/></body>')
        world.append(f'<camera name="cam{e}" pos="{ox + 0.45} {oy - 0.45} 0.4" xyaxes="0.707 0.707 0 -0.4 0.4 0.82"/>')
    xml = f'''<mujoco><option timestep="{1/240}"/><compiler angle="radian"/>
    <visual><global offwidth="{cam_px}" offheight="{cam_px}"/><quality shadowsize="0"/></visual>
    <asset>{"".join(assets)}</asset>
    <worldbody><light pos="0 0 3" dir="0 0 -1" directional="true"/><geom type="plane" size="4 4 .1" rgba=".8 .8 .8 1"/>{"".join(world)}</worldbody></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)


def launch(m, d, rng, n_sph, step):
    """Re-launch every sphere at its env's object from a random direction (ballistic, 0.25 s flight)."""
    g = 9.81; tf = 0.25
    for e in range(GRID * GRID):
        tgt = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'obj{e}')]
        for s in range(n_sph):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f's{e}_{s}'); j = m.body_jntadr[b]
            qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
            ang = rng.uniform(0, 2 * np.pi); start = tgt + np.array([0.5 * np.cos(ang), 0.5 * np.sin(ang), 0.15])
            v = (tgt - start) / tf; v[2] += 0.5 * g * tf
            d.qpos[qa:qa + 3] = start; d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]; d.qvel[va:va + 3] = v; d.qvel[va + 3:va + 6] = 0


def bench_physics(m, n_sph, steps, sub=4):
    d = mujoco.MjData(m); rng = np.random.default_rng(0); mujoco.mj_forward(m, d)
    for _ in range(120): mujoco.mj_step(m, d)                       # settle
    t0 = time.perf_counter(); ncon = 0
    for k in range(steps):
        if k % 45 == 0: launch(m, d, rng, n_sph, k)                 # every 0.75 s at 60 Hz
        for _ in range(sub): mujoco.mj_step(m, d)
        ncon += d.ncon
    dt = time.perf_counter() - t0
    return dict(env_steps_per_s=GRID * GRID * steps / dt, steps_per_s=steps / dt, physics_hz_per_s=steps * sub / dt,
                realtime_factor=steps / 60 / dt, mean_contacts=ncon / steps)


def bench_render(m, frames, px):
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, px, px); cams = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, f'cam{e}') for e in range(GRID * GRID)]
    for c in cams[:3]: r.update_scene(d, c); r.render()             # warm-up (texture upload)
    t0 = time.perf_counter()
    for _ in range(frames):
        for c in cams: r.update_scene(d, c); r.render()
    dt = time.perf_counter() - t0
    r.close()
    return dict(frames_per_s=frames / dt, camera_images_per_s=frames * len(cams) / dt)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('variants'); ap.add_argument('--object', required=True)
    ap.add_argument('--out', default='results_mujoco.json'); ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--frames', type=int, default=20); ap.add_argument('--cam-px', type=int, default=128)
    ap.add_argument('--n-spheres', type=int, default=5); ap.add_argument('--physics-only', action='store_true'); ap.add_argument('--render-only', action='store_true')
    ap.add_argument('--only', nargs='*', help='run only these cases (names as printed)')
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.variants, 'manifest.json')))
    obj = inertial(a.object, os.path.basename(os.path.normpath(a.object)))
    res = dict(engine=f'MuJoCo {mujoco.__version__} (CPU, 1 thread)', envs=GRID * GRID, n_spheres=a.n_spheres, physics_hz=240, control_hz=60,
               cam_px=a.cam_px, physics={}, render={}, gl=None)
    if not a.render_only:
        for col in man['collision']:
            if a.only and f'col:{col}' not in a.only: continue
            m = build(a.variants, man, col, 'box_plain', obj, a.n_spheres, 0.02, 0.05, a.cam_px)
            r = bench_physics(m, a.n_spheres, a.steps); res['physics'][col] = r
            print(f"physics  col={col:7s}  {r['env_steps_per_s']:9.0f} env-steps/s  RTF x{r['realtime_factor']:.1f}  contacts {r['mean_contacts']:.0f}", flush=True)
    if not a.physics_only:
        for vis in man['visual']:
            if a.only and f'vis:{vis}' not in a.only: continue
            m = build(a.variants, man, 'box', vis, obj, a.n_spheres, 0.02, 0.05, a.cam_px)
            r = bench_render(m, a.frames, a.cam_px); r.update(faces=man['visual'][vis]['faces'], tex_px=man['visual'][vis].get('tex_px', 0))
            res['render'][vis] = r
            print(f"render   vis={vis:16s} {r['faces']:7d} faces tex {r['tex_px']:5d}  {r['frames_per_s']:7.1f} FPS (25 cams)", flush=True)
    try:
        from OpenGL import GL; res['gl'] = GL.glGetString(GL.GL_RENDERER).decode()
    except Exception: pass
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
