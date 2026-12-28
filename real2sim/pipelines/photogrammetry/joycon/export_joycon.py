"""Textured scan -> Joy-Con frame in metres (x = long axis, z up, back on z = 0). Writes OUT/joycon.obj/.mtl/png.
Usage: python3 export_joycon.py TEXTURED_OBJ FRAME_JSON OUT_DIR"""
import sys, os, json
import numpy as np, trimesh
obj, frf, out = sys.argv[1:4]
fr = json.load(open(frf)); o = np.array(fr['origin']); B = np.stack([fr['axis'], fr['side'], fr['up']])
m = trimesh.load(obj, process=False)
L = (np.asarray(m.vertices) - o) @ B.T
L[:, 2] -= fr['back_offset']; L /= fr['units_per_mm'] * 1000
L[:, :2] -= (L[:, :2].max(0) + L[:, :2].min(0)) / 2; L[:, 2] -= L[:, 2].min()
os.makedirs(out, exist_ok=True)
m.visual.material.image.convert('RGB').save(os.path.join(out, 'joycon_texture.png'))
uv = np.asarray(m.visual.uv)
open(os.path.join(out, 'joycon.mtl'), 'w').write('newmtl mat\nKd 1 1 1\nmap_Kd joycon_texture.png\n')
with open(os.path.join(out, 'joycon.obj'), 'w') as f:
    f.write('mtllib joycon.mtl\nusemtl mat\n')
    f.write(''.join(f'v {p:.7f} {q:.7f} {r:.7f}\n' for p, q, r in L))
    f.write(''.join(f'vt {u:.6f} {v:.6f}\n' for u, v in uv))
    f.write(''.join(f'f {i+1}/{i+1} {j+1}/{j+1} {k+1}/{k+1}\n' for i, j, k in m.faces))
ext = (L.max(0) - L.min(0)) * 1000
t = trimesh.Trimesh(L, m.faces); print('size mm', ext.round(1), 'watertight', t.is_watertight, 'volume cm3', round(t.volume * 1e6, 1))
