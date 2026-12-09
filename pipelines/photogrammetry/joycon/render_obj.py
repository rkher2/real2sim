"""Render a textured OBJ (z-up, metres) from 6 angles with MuJoCo. Usage: MUJOCO_GL=egl python3 render_obj.py OBJ PNG OUT.png"""
import sys, os, numpy as np, mujoco
from PIL import Image
obj, tex, out = sys.argv[1:4]
xml = f'''<mujoco><asset><texture name="t" type="2d" file="{os.path.abspath(tex)}"/><material name="m" texture="t"/>
<mesh name="v" file="{os.path.abspath(obj)}"/></asset><visual><global offwidth="900" offheight="675"/><headlight ambient=".55 .55 .55" diffuse=".5 .5 .5"/></visual>
<worldbody><geom type="mesh" mesh="v" material="m"/></worldbody></mujoco>'''
m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 675, 900); cam = mujoco.MjvCamera()
c = m.mesh_vert.reshape(-1, 3).mean(0); size = np.ptp(m.mesh_vert.reshape(-1, 3), 0).max()
imgs = []
for az, el, dist in [(90, -60, 1.3), (-90, -60, 1.3), (90, -89, 1.2), (0, -25, 1.3), (180, -25, 1.3), (45, 30, 1.4)]:
    cam.lookat[:] = c; cam.azimuth, cam.elevation, cam.distance = az, el, dist * size
    r.update_scene(d, cam); imgs.append(r.render())
Image.fromarray(np.vstack([np.hstack(imgs[i:i + 2]) for i in range(0, 6, 2)])).save(out); print('ok')
