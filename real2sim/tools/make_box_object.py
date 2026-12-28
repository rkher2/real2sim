#!/usr/bin/env python3
"""
make_box_object.py - build a box-shaped object (book, cereal box, brick...) for MuJoCo and URDF,
with photos mapped onto its faces.

For box-shaped objects this beats scanning: exact flat faces, exact size, exact inertia.

Usage:
    python3 make_box_object.py --name book --length-cm 20.3 --width-cm 13.5 --thickness-cm 2.8 \
        --mass-g 380 --faces-dir source/

Face images (put them in --faces-dir; any you leave out get a plain color):
    front.png   the top face (e.g. a book's front cover), upright
    back.png    the bottom face (back cover), upright
    spine.png   the long side face at +Y (a book's spine), text reading left to right
                once the image is turned so the object's top is on the left
    pages.png   used for the remaining three edges (page block), stripes running vertically
Each image should be cropped tightly to that face. Upright means the object's top edge
(along +X, its length) is at the top of the image. Images are stretched to the measured size.

Output: <out>/<name>.xml, scene.xml, <name>.urdf, meshes/ (textured box mesh + texture).
View:   python3 -m mujoco.viewer --mjcf=<out>/scene.xml
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser(description="Textured box object -> MuJoCo / URDF")
    p.add_argument("--name", required=True)
    p.add_argument("--length-cm", type=float, required=True, help="Longest side (along X)")
    p.add_argument("--width-cm", type=float, required=True, help="Middle side (along Y)")
    p.add_argument("--thickness-cm", type=float, required=True, help="Shortest side (along Z)")
    p.add_argument("--mass-g", type=float, required=True)
    p.add_argument("--faces-dir", default=None, help="Folder with front/back/spine/pages .png")
    p.add_argument("--friction", type=float, default=0.5, help="Estimate; measure with a tilt test")
    p.add_argument("--color", default="0.6 0.6 0.6", help="RGB 0-1 for faces without an image")
    p.add_argument("--out", default=None, help="Output folder (default: ./<name>)")
    args = p.parse_args()

    name = args.name.replace(" ", "_")
    out = Path(args.out or name).expanduser().resolve()
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    L, Wd, T = args.length_cm / 100, args.width_cm / 100, args.thickness_cm / 100
    mass = args.mass_g / 1000
    px_per_m = 8000                                   # 80 px per cm in the texture

    fill = tuple(int(float(c) * 255) for c in args.color.split())
    def image(key):
        if args.faces_dir:
            f = Path(args.faces_dir).expanduser() / f"{key}.png"
            if f.exists():
                return Image.open(f).convert("RGB")
        return Image.new("RGB", (16, 16), fill)

    X, Y, Z = np.eye(3)
    # face: outward normal n, image-up direction u, size (right, up), image key
    faces = [
        (Z, X, (Wd, L), "front"),
        (-Z, X, (Wd, L), "back"),
        (Y, X, (T, L), "spine"),
        (-Y, X, (T, L), "pages"),
        (X, Y, (T, Wd), "pages"),
        (-X, Y, (T, Wd), "pages"),
    ]
    half = np.array([L, Wd, T]) / 2

    tiles, x = [], 0
    for n, u, (sw, sh), key in faces:
        pw, ph = max(int(round(sw * px_per_m)), 8), max(int(round(sh * px_per_m)), 8)
        tiles.append((x, pw, ph, image(key).resize((pw, ph), Image.LANCZOS)))
        x += pw + 8
    aw, ah = x, max(t[2] for t in tiles)
    atlas = Image.new("RGB", (aw, ah), fill)
    for x0, pw, ph, img in tiles:
        atlas.paste(img, (x0, 0))
    atlas.save(out / "meshes" / f"{name}_texture.png")

    V, VT, F = [], [], []
    for (n, u, (sw, sh), key), (x0, pw, ph, _) in zip(faces, tiles):
        r = np.cross(u, n)
        c = n * half[np.argmax(np.abs(n))]
        base = len(V)
        for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            V.append(c + a * sw / 2 * r + b * sh / 2 * u)
            VT.append(((x0 + (0 if a < 0 else pw)) / aw, 1 - (0 if b > 0 else ph) / ah))
        F += [(base, base + 1, base + 2), (base, base + 2, base + 3)]

    (out / "meshes" / f"{name}_visual.mtl").write_text(
        f"newmtl {name}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd {name}_texture.png\n")
    lines = [f"mtllib {name}_visual.mtl", f"usemtl {name}"]
    lines += [f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in V]
    lines += [f"vt {t[0]:.6f} {t[1]:.6f}" for t in VT]
    lines += [f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}" for a, b, c in F]
    (out / "meshes" / f"{name}_visual.obj").write_text("\n".join(lines) + "\n")

    Ixx = mass / 12 * (Wd**2 + T**2)
    Iyy = mass / 12 * (L**2 + T**2)
    Izz = mass / 12 * (L**2 + Wd**2)

    (out / f"{name}.xml").write_text(f'''<mujoco model="{name}">
  <asset>
    <texture name="{name}_tex" type="2d" file="meshes/{name}_texture.png"/>
    <material name="{name}_mat" texture="{name}_tex" specular="0.1" shininess="0.1"/>
    <mesh name="{name}_visual" file="meshes/{name}_visual.obj"/>
  </asset>
  <worldbody>
    <body name="{name}" pos="0 0 {T / 2 + 0.05:.4f}">
      <freejoint name="{name}_free"/>
      <inertial pos="0 0 0" mass="{mass:.6g}" diaginertia="{Ixx:.6g} {Iyy:.6g} {Izz:.6g}"/>
      <geom name="{name}_visual" type="mesh" mesh="{name}_visual" material="{name}_mat"
            contype="0" conaffinity="0" group="2"/>
      <geom name="{name}_collision" type="box" size="{L / 2:.6g} {Wd / 2:.6g} {T / 2:.6g}"
            group="3" friction="{args.friction} 0.005 0.0001" rgba="0.2 0.6 0.9 0.3"/>
    </body>
  </worldbody>
</mujoco>
''')

    (out / "scene.xml").write_text(f'''<mujoco model="{name}_scene">
  <include file="{name}.xml"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35"/>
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
      <inertia ixx="{Ixx:.6g}" ixy="0" ixz="0" iyy="{Iyy:.6g}" iyz="0" izz="{Izz:.6g}"/>
    </inertial>
    <visual>
      <geometry><mesh filename="meshes/{name}_visual.obj"/></geometry>
    </visual>
    <collision>
      <geometry><box size="{L:.6g} {Wd:.6g} {T:.6g}"/></geometry>
    </collision>
  </link>
</robot>
''')
    density = mass / (L * Wd * T)
    print(f"Wrote {out} ({name}.xml, scene.xml, {name}.urdf, meshes/). "
          f"Density {density:.0f} kg/m^3.")
    print(f"View: python3 -m mujoco.viewer --mjcf={out / 'scene.xml'}")


if __name__ == "__main__":
    main()
