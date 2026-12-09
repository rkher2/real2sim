#!/usr/bin/env python3
"""
make_ball_object.py - build an accurate ball (baseball, plain ball) for MuJoCo and URDF.

Physics:  sphere collision shape plus a raised seam ridge (rows of small capsules, default
          0.8 mm high as on NCAA flat-seam balls), your measured size and mass, uniform inertia,
          and bounciness CALIBRATED by drop-testing in MuJoCo until the rebound matches your
          target coefficient of restitution (COR).
Visuals:  a sphere mesh with a generated texture: baseball seam + red double stitches
          (--style baseball), or a plain color (--style plain).

Usage (measure your ball: weigh it, and wrap a string around its widest part for circumference):
    python3 make_ball_object.py --name baseball --circumference-cm 23.2 --mass-g 145 --cor 0.55

Output: <out>/<name>.xml, scene.xml (ball dropping on a floor), <name>.urdf, meshes/
View:   python3 -m mujoco.viewer --mjcf=<out>/scene.xml
"""

import argparse
from pathlib import Path

import numpy as np
import mujoco
from PIL import Image


# ----------------------------------------------------------------------------- texture

def seam_curve(b=0.28, n=20000):
    """Classic two-panel ball seam on the unit sphere (a + b = 1 keeps it on the sphere)."""
    a = 1.0 - b
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = np.stack([a * np.cos(t) + b * np.cos(3 * t),
                  a * np.sin(t) - b * np.sin(3 * t),
                  2 * np.sqrt(a * b) * np.sin(2 * t)], axis=1)
    return p / np.linalg.norm(p, axis=1, keepdims=True)


W_IN, W_OUT = 0.008, 0.085      # stitch band either side of the seam, in radians of arc


class Seam:
    """The baseball seam, shared by the texture, the visual ridge and the collision ridge."""

    def __init__(self, n_stitches=108):
        C = seam_curve()
        T = np.roll(C, -1, axis=0) - np.roll(C, 1, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        seg = np.linalg.norm(np.roll(C, -1, axis=0) - C, axis=1)
        self.C, self.T, self.N = C, T, np.cross(C, T)      # N: in-surface, across the seam
        self.s_cum = np.concatenate([[0], np.cumsum(seg)[:-1]])
        self.length = seg.sum()                            # on the unit sphere
        self.period = self.length / n_stitches
        from scipy.spatial import cKDTree
        self.tree = cKDTree(C)

    def coords(self, P):
        """For unit directions P: |distance across the seam| (radians) and stitch phase."""
        _, idx = self.tree.query(P)
        d = P - self.C[idx]
        du = np.einsum("ij,ij->i", d, self.T[idx])
        dv = np.einsum("ij,ij->i", d, self.N[idx])
        phase = ((self.s_cum[idx] + du) / self.period) % 1.0
        return np.abs(dv), phase

    @staticmethod
    def ridge(av):
        """Raised-seam profile, 0..1: a bump over the stitch band on each side of the seam."""
        across = np.clip((av - W_IN) / (W_OUT - W_IN), 0, 1)
        return np.where((av > W_IN) & (av < W_OUT), np.sin(np.pi * across), 0.0)


def baseball_texture(seam, width, leather, stitch, seed=0):
    """Equirectangular texture (width x width/2) of a baseball."""
    H, W = width // 2, width
    theta = (np.arange(H) + 0.5) / H * np.pi              # 0 at north pole (top of image)
    phi = (np.arange(W) + 0.5) / W * 2 * np.pi
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    P = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    av, phase = seam.coords(P)

    rng = np.random.default_rng(seed)
    img = np.tile(np.array(leather, float), (P.shape[0], 1))
    img *= (1 + rng.normal(0, 0.015, (P.shape[0], 1)))     # subtle leather grain
    img[av < 0.007] *= 0.94                                # the seam line itself

    across = (av - W_IN) / (W_OUT - W_IN)                  # 0 at seam, 1 at stitch tip
    center = 0.5 + 0.55 * (across - 0.5)                   # slanted bar -> chevron (V) pattern
    on_stitch = (av > W_IN) & (av < W_OUT) & (np.abs(phase - center) < 0.24)
    shade = 0.85 + 0.3 * np.sin(np.pi * np.clip(across, 0, 1))[on_stitch, None]
    img[on_stitch] = np.array(stitch, float) * shade
    return Image.fromarray(np.clip(img, 0, 255).reshape(H, W, 3).astype(np.uint8))


def write_sphere_obj(path, mtl_name, radius, seam=None, seam_height=0.0, n_lon=96, n_lat=48):
    """UV sphere with equirectangular texture coordinates (OBJ convention: v=0 at bottom),
    optionally with the seam ridge raised out of the surface."""
    i, j = np.meshgrid(np.arange(n_lat + 1), np.arange(n_lon + 1), indexing="ij")
    th, ph = np.pi * i / n_lat, 2 * np.pi * j / n_lon      # extra column closes the UV seam
    D = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    r = np.full(len(D), radius)
    if seam is not None and seam_height > 0:
        av, _ = seam.coords(D / np.linalg.norm(D, axis=1, keepdims=True))
        r = r + seam_height * Seam.ridge(av)
    V = D * r[:, None]
    VT = np.stack([j.ravel() / n_lon, 1 - i.ravel() / n_lat], 1)
    F = []
    row = n_lon + 1
    for a_i in range(n_lat):
        for a_j in range(n_lon):
            a, b = a_i * row + a_j, a_i * row + a_j + 1
            c, d = (a_i + 1) * row + a_j + 1, (a_i + 1) * row + a_j
            if a_i != 0:
                F.append((a, d, b))
            if a_i != n_lat - 1:
                F.append((b, d, c))
    lines = [f"mtllib {mtl_name}.mtl", f"usemtl {mtl_name}"]
    lines += [f"v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f}" for v in V]
    lines += [f"vt {t[0]:.6f} {t[1]:.6f}" for t in VT]
    lines += [f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}" for a, b, c in F]
    Path(path).write_text("\n".join(lines) + "\n")


def write_ico_obj(path, mtl_name, radius, seam=None, seam_height=0.0, subdivisions=6):
    """Sphere of evenly sized triangles (icosphere), with equirectangular texture coordinates and
    the raised seam. Unlike a latitude/longitude sphere, it has no sliver triangles at the poles,
    which MuJoCo drops (leaving visible holes)."""
    import trimesh
    ico = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    D = np.asarray(ico.vertices, float)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    F = np.asarray(ico.faces, int)
    r = np.full(len(D), radius)
    if seam is not None and seam_height > 0:
        av, _ = seam.coords(D)
        r = r + seam_height * Seam.ridge(av)
    V = D * r[:, None]
    u = (np.arctan2(D[:, 1], D[:, 0]) % (2 * np.pi)) / (2 * np.pi)
    v = 1 - np.arccos(np.clip(D[:, 2], -1, 1)) / np.pi
    # faces that straddle the texture's wrap-around meridian: give them copies of their
    # low-u vertices shifted by +1, so the texture doesn't smear across the whole image
    fu = u[F]
    wrap = (fu.max(1) - fu.min(1)) > 0.5
    V, UVu, UVv = list(V), list(u), list(v)
    dup = {}
    for fi in np.where(wrap)[0]:
        for k in range(3):
            vi = F[fi, k]
            if u[vi] < 0.5:
                if vi not in dup:
                    dup[vi] = len(V)
                    V.append(V[vi]); UVu.append(u[vi] + 1.0); UVv.append(v[vi])
                F[fi, k] = dup[vi]
    V = np.array(V); UV = np.c_[UVu, UVv]
    lines = [f"mtllib {mtl_name}.mtl", f"usemtl {mtl_name}"]
    lines += [f"v {x[0]:.7f} {x[1]:.7f} {x[2]:.7f}" for x in V]
    lines += [f"vt {t[0]:.6f} {t[1]:.6f}" for t in UV]
    lines += [f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}" for a, b, c in F]
    Path(path).write_text("\n".join(lines) + "\n")


def seam_capsules(seam, radius, seam_height, spacing=0.005):
    """Collision ridge: two rows of capsules along the stitch bands, peaking seam_height above
    the ball's surface. Returns a list of (from_point, to_point, capsule_radius)."""
    rc = (W_OUT - W_IN) / 2 * radius                       # half the stitch band width
    r_axis = radius + seam_height - rc                     # capsule top reaches the ridge peak
    off = (W_IN + W_OUT) / 2                               # band middle, radians from the seam
    n = max(int(seam.length * radius / spacing), 24)
    pick = np.linspace(0, len(seam.C), n, endpoint=False).astype(int)
    caps = []
    for side in (1, -1):
        Q = seam.C[pick] * np.cos(off) + side * seam.N[pick] * np.sin(off)
        Q = Q / np.linalg.norm(Q, axis=1, keepdims=True) * r_axis
        for k in range(n):
            caps.append((Q[k], Q[(k + 1) % n], rc))
    return caps


# ----------------------------------------------------------------------------- physics

def drop_cor(radius, mass, timeconst, dampratio, timestep, h0=1.0):
    """Drop the ball from h0 (bottom of ball above floor); return the COR of the first impact,
    measured as rebound speed / impact speed (the definition of COR)."""
    xml = f'''<mujoco><option timestep="{timestep}"/><worldbody>
      <geom type="plane" size="1 1 0.1"/>
      <body pos="0 0 {h0 + radius}"><freejoint/>
        <geom type="sphere" size="{radius}" mass="{mass}" priority="1" condim="6"
              solref="{timeconst} {dampratio}"/></body></worldbody></mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    v_in = None
    while d.time < 4.0:
        v = d.qvel[2]
        mujoco.mj_step(m, d)
        if d.ncon > 0 and v_in is None:
            v_in = -v
        if v_in is not None and d.ncon == 0:
            return d.qvel[2] / v_in
    return float("nan")


CAL_HEIGHTS = (0.25, 0.5, 1.0, 2.0)              # drops used for calibration (m)
CHECK_HEIGHTS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)


def calibrate(radius, mass, target, timestep, timeconst):
    """Find the damping ratio whose average COR over several drop heights hits the target."""
    def mean_cor(dr):
        return np.mean([drop_cor(radius, mass, timeconst, dr, timestep, h) for h in CAL_HEIGHTS])
    lo, hi = 0.02, 1.0                                     # lower damping ratio = bouncier
    for _ in range(18):
        mid = (lo + hi) / 2
        if mean_cor(mid) > target:
            lo = mid
        else:
            hi = mid
    dr = (lo + hi) / 2
    check = [drop_cor(radius, mass, timeconst, dr, timestep, h) for h in CHECK_HEIGHTS]
    return dr, check


def seam_drop_test(radius, mass, inertia, contact, cap_xml, timestep, n=24, seed=0):
    """Drop the seamed ball from 1 m at random orientations; report COR and sideways kick."""
    rng = np.random.default_rng(seed)
    cors, kicks, seam_hits = [], [], 0
    for _ in range(n):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        xml = f'''<mujoco><option timestep="{timestep}"/><worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <body pos="0 0 {1.0 + radius + 0.002}" quat="{q[0]} {q[1]} {q[2]} {q[3]}"><freejoint/>
            <inertial pos="0 0 0" mass="{mass}" diaginertia="{inertia} {inertia} {inertia}"/>
            <geom name="ball" type="sphere" size="{radius}" {contact}/>
{cap_xml}
          </body></worldbody></mujoco>'''
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        v_in, hit_seam = None, False
        while d.time < 3:
            v = d.qvel[2]
            mujoco.mj_step(m, d)
            if d.ncon > 0 and v_in is None:
                v_in = -v
            for c in d.contact[:d.ncon]:
                if "_seam" in m.geom(c.geom1).name or "_seam" in m.geom(c.geom2).name:
                    hit_seam = True
            if v_in is not None and d.ncon == 0:
                cors.append(d.qvel[2] / v_in)
                kicks.append(np.linalg.norm(d.qvel[:2]))
                seam_hits += hit_seam
                break
    cors, kicks = np.array(cors), np.array(kicks)
    print(f"  Seam drop test ({len(cors)} random orientations, 1 m): landed on the seam in "
          f"{seam_hits}; COR {cors.min():.3f}-{cors.max():.3f} (mean {cors.mean():.3f}); "
          f"sideways kick up to {kicks.max() * 100:.1f} cm/s.")


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description="Accurate ball -> MuJoCo / URDF")
    p.add_argument("--name", default="baseball")
    size = p.add_mutually_exclusive_group(required=True)
    size.add_argument("--circumference-cm", type=float)
    size.add_argument("--diameter-cm", type=float)
    p.add_argument("--mass-g", type=float, required=True)
    p.add_argument("--cor", type=float, default=0.55,
                   help="Target coefficient of restitution on a hard floor (baseball ~0.5-0.56)")
    p.add_argument("--friction", type=float, default=0.5, help="Sliding friction (estimate)")
    p.add_argument("--rolling", type=float, default=0.0002,
                   help="Rolling resistance in meters (estimate; higher = stops sooner)")
    p.add_argument("--style", choices=["baseball", "plain"], default="baseball")
    p.add_argument("--color", default="236 232 220", help="Leather/body color, RGB 0-255")
    p.add_argument("--stitch-color", default="196 58 52", help="Stitch color, RGB 0-255")
    p.add_argument("--seam-height-mm", type=float, default=0.8,
                   help="How far the seam stands above the leather: ~0.8 for NCAA flat-seam balls, "
                        "~1.2 for raised-seam balls, 0 for a smooth sphere")
    p.add_argument("--timestep", type=float, default=0.00025,
                   help="Simulation timestep the ball is calibrated for. Bouncing needs a small "
                        "one: 0.00025 is accurate, 0.0005 is approximate, 0.002 is unreliable")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    name = args.name.replace(" ", "_")
    out = Path(args.out or name).expanduser().resolve()
    (out / "meshes").mkdir(parents=True, exist_ok=True)

    diameter = (args.diameter_cm if args.diameter_cm else args.circumference_cm / np.pi) / 100
    r, mass = diameter / 2, args.mass_g / 1000
    I = 0.4 * mass * r ** 2                                # uniform solid sphere
    density = mass / (4 / 3 * np.pi * r ** 3)

    # Contact time constant: ~10 timesteps, so each bounce is resolved over many steps
    timeconst = 10 * args.timestep
    dampratio, check = calibrate(r, mass, args.cor, args.timestep, timeconst)
    spread = max(check) - min(check)
    print(f"Calibrated bounce at timestep {args.timestep}: damping ratio {dampratio:.4f}.")
    print("  Measured COR by drop height: " +
          ", ".join(f"{h:g} m: {c:.3f}" for h, c in zip(CHECK_HEIGHTS, check)))
    if spread > 0.1:
        print(f"  WARNING: COR varies by {spread:.2f} across impact speeds, so bounces are "
              f"unreliable at this timestep. Use --timestep 0.00025 for accurate bouncing.")
    achieved = float(np.mean(check))

    leather = [float(c) for c in args.color.split()]
    stitch = [float(c) for c in args.stitch_color.split()]
    seam = Seam() if args.style == "baseball" else None
    seam_h = args.seam_height_mm / 1000 if seam else 0.0
    if seam:
        tex = baseball_texture(seam, 2048, leather, stitch)
    else:
        tex = Image.new("RGB", (64, 32), tuple(int(c) for c in leather))
    tex.save(out / "meshes" / f"{name}_texture.png")
    (out / "meshes" / f"{name}_visual.mtl").write_text(
        f"newmtl {name}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd {name}_texture.png\n")
    write_ico_obj(out / "meshes" / f"{name}_visual.obj", f"{name}_visual", r, seam, seam_h,
                  subdivisions=6 if seam_h > 0 else 4)  # fine enough for the 0.8 mm ridge

    contact = (f'priority="1" condim="6" friction="{args.friction} 0.005 {args.rolling}" '
               f'solref="{timeconst:.4g} {dampratio:.4f}"')
    caps = seam_capsules(seam, r, seam_h) if seam_h > 0 else []
    cap_xml = "\n".join(
        f'      <geom name="{name}_seam{k}" type="capsule" size="{rc:.6g}" '
        f'fromto="{a[0]:.6f} {a[1]:.6f} {a[2]:.6f} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f}" '
        f'group="3" mass="0" {contact} rgba="0.9 0.3 0.2 0.5"/>' for k, (a, b, rc) in enumerate(caps))
    if caps:
        print(f"Raised seam: {args.seam_height_mm:g} mm, modeled with {len(caps)} capsules.")
        seam_drop_test(r, mass, I, contact, cap_xml, args.timestep)

    (out / f"{name}.xml").write_text(f'''<mujoco model="{name}">
  <asset>
    <texture name="{name}_tex" type="2d" file="meshes/{name}_texture.png"/>
    <material name="{name}_mat" texture="{name}_tex" specular="0.2" shininess="0.3"/>
    <mesh name="{name}_visual" file="meshes/{name}_visual.obj"/>
  </asset>
  <worldbody>
    <body name="{name}" pos="0 0 {r + 0.5:.4f}">
      <freejoint name="{name}_free"/>
      <inertial pos="0 0 0" mass="{mass:.6g}" diaginertia="{I:.6g} {I:.6g} {I:.6g}"/>
      <geom name="{name}_visual" type="mesh" mesh="{name}_visual" material="{name}_mat"
            contype="0" conaffinity="0" group="2"/>
      <!-- bounce calibrated for timestep {args.timestep} (set it in your scene's option):
           COR {min(check):.3f}-{max(check):.3f} for drops of 5 cm to 4 m on a hard floor -->
      <geom name="{name}_collision" type="sphere" size="{r:.6g}" group="3" {contact}
            rgba="0.2 0.6 0.9 0.3"/>
      <!-- raised seam ridge: {args.seam_height_mm:g} mm, {len(caps)} capsules -->
{cap_xml}
    </body>
  </worldbody>
</mujoco>
''')

    (out / "scene.xml").write_text(f'''<mujoco model="{name}_scene">
  <include file="{name}.xml"/>
  <option timestep="{args.timestep}"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35"/>
    <global offwidth="1920" offheight="1080"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.80" rgb2="0.72 0.72 0.70"
             width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.3 1.5" dir="-0.2 0.2 -1"/>
    <geom name="floor" type="plane" size="1 1 0.05" material="grid"/>
  </worldbody>
</mujoco>
''')

    (out / f"{name}.urdf").write_text(f'''<?xml version="1.0"?>
<robot name="{name}">
  <link name="{name}">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{mass:.6g}"/>
      <inertia ixx="{I:.6g}" ixy="0" ixz="0" iyy="{I:.6g}" iyz="0" izz="{I:.6g}"/>
    </inertial>
    <visual>
      <geometry><mesh filename="meshes/{name}_visual.obj"/></geometry>
    </visual>
    <!-- URDF has no capsules, so the seam ridge is MuJoCo-only; this is the smooth sphere -->
    <collision>
      <geometry><sphere radius="{r:.6g}"/></geometry>
    </collision>
  </link>
</robot>
''')
    print(f"Wrote {out}: diameter {diameter * 100:.2f} cm, mass {args.mass_g:g} g, "
          f"density {density:.0f} kg/m^3, inertia {I:.3e} kg m^2.")
    print(f"View: python3 -m mujoco.viewer --mjcf={out / 'scene.xml'}")


if __name__ == "__main__":
    main()
