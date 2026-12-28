"""Render a textured OBJ with MuJoCo from several angles, table plane flattened to z = 0.
Usage: MUJOCO_GL=egl python3 render_pencil.py OBJ ROI_JSON PLANE_JSON OUT.png"""
import sys, os, json, tempfile
import numpy as np
import trimesh, mujoco
from PIL import Image

obj, roi_f, plane_f, out = sys.argv[1:5]
roi = json.load(open(roi_f)); pl = json.load(open(plane_f))
n = np.array(pl['table_normal']); p0 = np.array(pl['table_point'])
ax = np.array(roi['axis']); ax = ax - (ax @ n) * n; ax /= np.linalg.norm(ax)
sd = np.cross(n, ax)
m = trimesh.load(obj, process=False)
V = np.asarray(m.vertices) - p0
Vl = np.c_[V @ ax, V @ sd, V @ n]
Vl[:, :2] -= (Vl[:, :2].max(0) + Vl[:, :2].min(0)) / 2
uv = np.asarray(m.visual.uv)
tmp = tempfile.mkdtemp()
img = m.visual.material.image.convert('RGB'); img.save(os.path.join(tmp, 'tex.png'))
with open(os.path.join(tmp, 'm.obj'), 'w') as f:
    f.write(''.join(f'v {a:.6f} {b:.6f} {c:.6f}\n' for a, b, c in Vl))
    f.write(''.join(f'vt {u:.6f} {v:.6f}\n' for u, v in uv))
    f.write(''.join(f'f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}\n' for a, b, c in m.faces))
L = np.ptp(Vl[:, 0])
xml = f'''<mujoco><option gravity="0 0 0"/>
<visual><headlight diffuse="0.75 0.75 0.75" ambient="0.4 0.4 0.4"/><global offwidth="1800" offheight="900"/></visual>
<asset><texture name="t" type="2d" file="{tmp}/tex.png"/><material name="m" texture="t"/>
<mesh name="v" file="{tmp}/m.obj"/></asset>
<worldbody><geom type="mesh" mesh="v" material="m"/></worldbody></mujoco>'''
M = mujoco.MjModel.from_xml_string(xml); D = mujoco.MjData(M); mujoco.mj_forward(M, D)
r = mujoco.Renderer(M, 450, 900); cam = mujoco.MjvCamera()
imgs = []
for az, el, dist, look in [(90, -30, 1.0 * L, (0, 0, 0)), (270, -20, 1.0 * L, (0, 0, 0)),
                           (90, -89, 0.9 * L, (0, 0, 0)), (90, 60, 0.9 * L, (0, 0, 0)),
                           (200, -20, 0.25 * L, (-0.42 * L, 0, 0)), (340, -20, 0.25 * L, (0.42 * L, 0, 0))]:
    cam.azimuth, cam.elevation, cam.distance = az, el, dist
    cam.lookat[:] = look
    r.update_scene(D, cam); imgs.append(r.render())
Image.fromarray(np.vstack([np.hstack(imgs[i:i + 2]) for i in range(0, 6, 2)])).save(out)
print('ok')
