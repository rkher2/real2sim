"""Put the textured scan into a table frame (x = pencil axis, z up, bottom on z=0), in metres.
Scale: standard No. 2 pencil body is 6.35 mm across the flats (= its height when lying on a flat).
Usage: python3 export_pencil.py OBJ ROI_JSON PLANE_JSON OUT_DIR [--across-flats-mm 6.35]"""
import sys, os, json, argparse
import numpy as np, trimesh
ap = argparse.ArgumentParser(); ap.add_argument('obj'); ap.add_argument('roi'); ap.add_argument('plane'); ap.add_argument('out')
ap.add_argument('--across-flats-mm', type=float, default=6.35); a = ap.parse_args()
roi = json.load(open(a.roi)); pl = json.load(open(a.plane))
n = np.array(pl['table_normal']); p0 = np.array(pl['table_point'])
ax = np.array(roi['axis']); ax = ax - (ax @ n) * n; ax /= np.linalg.norm(ax); sd = np.cross(n, ax)
m = trimesh.load(a.obj, process=False)
V = np.asarray(m.vertices) - p0; L = np.c_[V @ ax, V @ sd, V @ n]
L[:, :2] -= (L[:, :2].max(0) + L[:, :2].min(0)) / 2; L[:, 2] -= L[:, 2].min()
# body height = median top height over the middle 60% of the length
x = L[:, 0]; lo, hi = np.percentile(x, [20, 80]); mid = (x > lo) & (x < hi)
bins = np.linspace(lo, hi, 40); tops = [L[mid & (x >= b0) & (x < b1), 2].max() for b0, b1 in zip(bins[:-1], bins[1:]) if (mid & (x >= b0) & (x < b1)).any()]
body = float(np.median(tops)); s = a.across_flats_mm / 1000 / body
L *= s
os.makedirs(a.out, exist_ok=True)
img = m.visual.material.image.convert('RGB'); img.save(os.path.join(a.out, 'pencil_texture.png'))
uv = np.asarray(m.visual.uv)
with open(os.path.join(a.out, 'pencil.mtl'), 'w') as f: f.write('newmtl mat\nKd 1 1 1\nmap_Kd pencil_texture.png\n')
with open(os.path.join(a.out, 'pencil.obj'), 'w') as f:
    f.write('mtllib pencil.mtl\nusemtl mat\n')
    f.write(''.join(f'v {p:.7f} {q:.7f} {r:.7f}\n' for p, q, r in L))
    f.write(''.join(f'vt {u:.6f} {v:.6f}\n' for u, v in uv))
    f.write(''.join(f'f {i+1}/{i+1} {j+1}/{j+1} {k+1}/{k+1}\n' for i, j, k in m.faces))
ext = L.max(0) - L.min(0)
tm = trimesh.Trimesh(L, m.faces, process=True)
print(json.dumps({'units_per_mm': 1 / (s * 1000), 'length_mm': ext[0] * 1000, 'width_mm': ext[1] * 1000, 'height_mm': ext[2] * 1000,
                  'body_height_units': body, 'watertight': tm.is_watertight, 'volume_cm3': tm.volume * 1e6}, indent=1))
