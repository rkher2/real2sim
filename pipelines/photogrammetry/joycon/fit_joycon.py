"""Scan-fitted smooth Joy-Con model (v3).
Every shape parameter below is measured from the scan's height map (model2/topf.npy), except where marked SPEC/ASSUMED:
  - outline: the scanned (photo-trimmed) outline, low-pass filtered (Fourier, N harmonics) into a smooth closed curve
  - top-edge rounding: the scan's median edge profile (height vs distance from the outline), smoothed and made monotone
  - stick + 4 buttons: rounded cylinders at the scanned centres, scanned diameters and heights
  - thickness 13.9 mm: SPEC (back not visible);  back-edge rounding: ASSUMED equal to the front
The solid is the zero level set of a smooth field, meshed with marching cubes at 0.2 mm -> no voxel/noise chop.
Texture: shell colour measured from the pre-powder photos; controls dark grey; black rail on the scanned rail side.
Usage: python3 fit_joycon.py MODEL_DIR OUT_DIR [--harmonics 24]"""
import json, argparse, os
import numpy as np, cv2, trimesh
from scipy import ndimage
from skimage import measure

ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out')
ap.add_argument('--harmonics', type=int, default=24); ap.add_argument('--res', type=float, default=0.2)
ap.add_argument('--thickness-mm', type=float, default=13.9)
ap.add_argument('--shell-rgb', default='50,113,151'); ap.add_argument('--control-rgb', default='42,42,46')
ap.add_argument('--rail-rgb', default='30,30,32')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
t = np.load(os.path.join(a.model, 'topf.npy'))                       # mm above face plane, NaN outside
g = json.load(open(os.path.join(a.model, 'grid.json'))); fr = json.load(open(os.path.join(a.model, 'frame.json')))
mm = g['cell'] / fr['units_per_mm']
fp = np.isfinite(t)
d_in = (ndimage.distance_transform_edt(fp) - 0.5) * mm

# --- outline: rounded rectangle (straight long sides, as on the real part), 4 corner radii fitted to the scan ---
cnts, _ = cv2.findContours(fp.astype(np.uint8).T.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(float) * mm + 0.5 * mm
x0, x1 = c[:, 0].min(), c[:, 0].max()
cols_ = [i for i in range(fp.shape[0]) if fp[i].any()]
cols_ = cols_[int(0.2 * len(cols_)):int(0.8 * len(cols_))]
yc0 = np.mean([np.nonzero(fp[i])[0].min() for i in cols_]) * mm
yc1 = np.mean([np.nonzero(fp[i])[0].max() + 1 for i in cols_]) * mm      # mean straight-side positions, middle 60%
ctr = np.array([(x0 + x1) / 2, (yc0 + yc1) / 2]); hb = np.array([(x1 - x0) / 2, (yc1 - yc0) / 2])
def sd_rrect(px, py, radii):        # radii for quadrants (+x+y, +x-y, -x+y, -x-y); returns + inside
    qx, qy = px - ctr[0], py - ctr[1]
    r = np.where(qx > 0, np.where(qy > 0, radii[0], radii[1]), np.where(qy > 0, radii[2], radii[3]))
    ax_, ay_ = np.abs(qx) - hb[0] + r, np.abs(qy) - hb[1] + r
    d = np.minimum(np.maximum(ax_, ay_), 0) + np.hypot(np.maximum(ax_, 0), np.maximum(ay_, 0)) - r
    return -d
radii = [2.0] * 4; quad = [(c[:, 0] > ctr[0]) & (c[:, 1] > ctr[1]), (c[:, 0] > ctr[0]) & (c[:, 1] <= ctr[1]),
                          (c[:, 0] <= ctr[0]) & (c[:, 1] > ctr[1]), (c[:, 0] <= ctr[0]) & (c[:, 1] <= ctr[1])]
for q in range(4):
    best = None
    for rr in np.arange(0.5, min(hb) * 2, 0.25):
        rad = list(radii); rad[q] = min(rr, hb.min())
        e = np.mean(np.abs(sd_rrect(c[quad[q], 0], c[quad[q], 1], rad)))
        if best is None or e < best[0]: best = (e, rad[q])
    radii[q] = best[1]
dev = np.abs(sd_rrect(c[:, 0], c[:, 1], radii))
print(f'outline: rounded rectangle {2 * hb[0]:.1f} x {2 * hb[1]:.1f} mm, corner radii {np.round(radii, 1)} mm; '
      f'scanned outline within {np.median(dev):.2f} mm median, {np.percentile(dev, 95):.2f} mm p95')
poly = np.c_[[x0 - 1, x1 + 1, x1 + 1, x0 - 1], [yc0 - 1, yc0 - 1, yc1 + 1, yc1 + 1]]   # bounds only

# --- edge profile: median scanned height vs distance from the outline (away from the controls) ---
ctl_mask = (t > 0.5) & (d_in > 2.5)
bins = np.arange(0, 5.01, 0.25); prof = []
for b0 in bins:
    sel = fp & ~ctl_mask & (d_in >= b0) & (d_in < b0 + 0.25)
    prof.append(np.median(t[sel]) if sel.sum() > 30 else np.nan)
prof = np.array(prof); okp = np.isfinite(prof); prof = np.interp(bins, bins[okp], prof[okp])
prof = np.minimum(np.maximum.accumulate(np.array(prof)), 0.0)        # monotone, never above the face
prof = ndimage.gaussian_filter1d(prof, 1.0); prof[-3:] = 0
edge_drop = -prof[0]
print('edge profile (mm below face at 0, 0.5, 1, 1.5, 2, 2.5, 3 mm in):', np.round(-prof[[0, 2, 4, 6, 8, 10, 12]], 2))

# --- controls: connected raised regions -> centre, diameter, height ---
lab, n = ndimage.label(ctl_mask)
ctrls = []
for k in range(1, n + 1):
    m = lab == k; area = m.sum() * mm * mm
    if area < 10: continue
    ii, jj = np.nonzero(m)
    ctrls.append(dict(x=ii.mean() * mm, y=jj.mean() * mm, d=2 * np.sqrt(area / np.pi), h=np.percentile(t[m], 90)))
ctrls.sort(key=lambda q: -q['d'])
stick, buttons = ctrls[0], ctrls[1:5]
bd = float(np.median([b['d'] for b in buttons])); bh = float(np.median([b['h'] for b in buttons]))
for b in buttons: b['d'], b['h'] = bd, bh                          # the four face buttons are identical parts
print(f"stick: dia {stick['d']:.1f} mm, top {stick['h']:.1f} mm above face; buttons (x{len(buttons)}): dia {bd:.1f} mm, "
      f"{bh:.1f} mm proud")

# --- fields on a fine grid ---
r = a.res; T = a.thickness_mm
xmin, ymin = poly.min(0) - 1; xmax, ymax = poly.max(0) + 1
xs = np.arange(xmin, xmax, r); ys = np.arange(ymin, ymax, r)
X, Y = np.meshgrid(xs, ys, indexing='ij')
sd = sd_rrect(X, Y, radii)
top = np.interp(np.clip(sd, 0, None), np.r_[bins, 50], np.r_[prof, 0])
def rounded_cyl(cx, cy, dia, h, er):
    rad = np.hypot(X - cx, Y - cy); R = dia / 2
    er = min(er, h, R)
    inner = np.clip(R - rad, 0, None)
    return np.where(inner >= er, h, np.where(inner > 0, h - er + np.sqrt(np.clip(er**2 - (er - inner)**2, 0, None)), -1e3))
bump = rounded_cyl(stick['x'], stick['y'], stick['d'], stick['h'], 2.0)
for b in buttons: bump = np.maximum(bump, rounded_cyl(b['x'], b['y'], b['d'], b['h'], 0.6))
top = np.maximum(top, bump)
bottom = -T + np.interp(np.clip(sd, 0, None), np.r_[bins, 50], np.r_[-prof, 0])    # ASSUMED: back edge = front edge
zs = np.arange(-T - 1, top.max() + 1, r)
Z = zs[None, None, :]
F = np.minimum(np.minimum(sd[:, :, None], top[:, :, None] - Z), Z - bottom[:, :, None])   # > 0 inside
F = ndimage.gaussian_filter(F, 0.6)
v, f, _, _ = measure.marching_cubes(np.pad(F, 1, constant_values=-1), 0.0)
v = (v - 1) * r; v[:, 0] += xmin; v[:, 1] += ymin; v[:, 2] += zs[0]
m = trimesh.Trimesh(v, f, process=True)
if m.volume < 0: m.invert()
m = m.simplify_quadric_decimation(face_count=60000) if len(m.faces) > 60000 else m
m.merge_vertices()
if not m.is_watertight: trimesh.repair.fill_holes(m)
ext = m.bounds[1] - m.bounds[0]
print(f'mesh: {len(m.faces)} faces, watertight {m.is_watertight}, size {ext.round(1)} mm, volume {m.volume / 1000:.1f} cm^3')

# --- colours per face: controls / rail / shell, via a 3-swatch texture (each face gets its own vertices) ---
Fv = m.vertices[m.faces]; fc = Fv.mean(1); fn = m.face_normals
def in_ctrl(p):
    k = np.zeros(len(p), bool)
    for q in [stick] + buttons:
        k |= np.hypot(p[:, 0] - q['x'], p[:, 1] - q['y']) < q['d'] / 2 + 0.3
    return k
ctrl = in_ctrl(fc) & (fc[:, 2] > 0.1)
rail_sgn = 1                                     # rail on the +side (measured: dark walls on +side)
sd_f = sd_rrect(fc[:, 0], fc[:, 1], radii)
straight = (fc[:, 0] > ctr[0] - hb[0] + radii[2 if rail_sgn > 0 else 3]) & (fc[:, 0] < ctr[0] + hb[0] - radii[0 if rail_sgn > 0 else 1])
rail = (rail_sgn * fn[:, 1] > 0.6) & straight & (sd_f < 1.0) & ~ctrl
cls = np.where(ctrl, 1, np.where(rail, 2, 0))
cols = np.array([[int(q) for q in a.shell_rgb.split(',')], [int(q) for q in a.control_rgb.split(',')],
                 [int(q) for q in a.rail_rgb.split(',')]], np.uint8)
img = np.repeat(np.repeat(cols[None, :, :], 16, 0), 16, 1)          # 16 x 48 px, three swatches
uvc = np.array([[(16 * k + 8) / 48, 0.5] for k in range(3)])
print(f'faces: {np.mean(cls == 0):.0%} shell, {np.mean(cls == 1):.0%} controls, {np.mean(cls == 2):.0%} rail')
# share vertices between faces of the same colour (smooth shading), split only along colour borders
keyv = m.faces * 3 + cls[:, None]
uk, inv = np.unique(keyv.ravel(), return_inverse=True)
m = trimesh.Trimesh(m.vertices[uk // 3], inv.reshape(-1, 3), process=False)
uv = uvc[uk % 3]
# write in metres, centred, back on z = 0  (image row 0 = ymin, so v is flipped above)
V = m.vertices.copy(); V[:, :2] -= (V[:, :2].max(0) + V[:, :2].min(0)) / 2; V[:, 2] -= V[:, 2].min(); V /= 1000
from PIL import Image
Image.fromarray(img).save(os.path.join(a.out, 'joycon_texture.png'))
open(os.path.join(a.out, 'joycon.mtl'), 'w').write('newmtl mat\nKd 1 1 1\nmap_Kd joycon_texture.png\n')
with open(os.path.join(a.out, 'joycon.obj'), 'w') as fo:
    fo.write('mtllib joycon.mtl\nusemtl mat\n')
    fo.write(''.join(f'v {p:.7f} {q:.7f} {w:.7f}\n' for p, q, w in V))
    fo.write(''.join(f'vt {p:.6f} {q:.6f}\n' for p, q in uv))
    fo.write(''.join(f'f {i+1}/{i+1} {j+1}/{j+1} {k+1}/{k+1}\n' for i, j, k in m.faces))
json.dump(dict(outline_harmonics=a.harmonics, outline_dev_median_mm=float(np.median(dev)), edge_profile_mm=prof.tolist(),
               stick=stick, buttons=buttons, thickness_mm=T, size_mm=ext.tolist()),
          open(os.path.join(a.out, 'fit_params.json'), 'w'), indent=1, default=float)
