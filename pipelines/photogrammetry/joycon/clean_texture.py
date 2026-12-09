"""Clean the Joy-Con texture atlas.
- Raised controls on the face (stick, buttons): keep the photo texture.
- The shell (flat face, rounded rim, ends, back): the clean shell colour measured from the pre-powder photos
  (the powder streaks and blanket bleed are removed; the real shell is a uniform matte blue).
- The rail side wall: dark grey (the black rail).
Usage: python3 clean_texture.py TEXTURED_OBJ FRAME_JSON OUT_ATLAS.jpg [--shell-rgb 50,113,151]"""
import json, argparse
import numpy as np, cv2, trimesh

ap = argparse.ArgumentParser(); ap.add_argument('obj'); ap.add_argument('frame'); ap.add_argument('out')
ap.add_argument('--shell-rgb', default='50,113,151'); ap.add_argument('--rail-rgb', default='38,38,40')
ap.add_argument('--raised-mm', type=float, default=0.5)
a = ap.parse_args()
fr = json.load(open(a.frame)); o = np.array(fr['origin']); B = np.stack([fr['axis'], fr['side'], fr['up']])
m = trimesh.load(a.obj, process=False)
L = (np.asarray(m.vertices) - o) @ B.T / fr['units_per_mm']          # mm, z = height above the face plane
F = np.asarray(m.faces); uv = np.asarray(m.visual.uv)
atlas = np.asarray(m.visual.material.image.convert('RGB'))[:, :, ::-1].copy()   # BGR
Hh, Ww = atlas.shape[:2]
fc = L[F].mean(1)
fn = np.cross(L[F[:, 1]] - L[F[:, 0]], L[F[:, 2]] - L[F[:, 0]]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12

# face id map of the atlas
fid = np.full((Hh, Ww), -1, np.int32)
P = np.stack([uv[F][:, :, 0] * Ww, (1 - uv[F][:, :, 1]) * Hh], 2)
for i, tri in enumerate(np.round(P * 4).astype(np.int32)):
    cv2.fillConvexPoly(fid, tri, i, lineType=cv2.LINE_8, shift=2)

# rail side: the long side whose walls look darkest in the photos
smid = np.median(L[:, 1]); wall = np.abs(fn[:, 2]) < 0.5
V = cv2.cvtColor(atlas, cv2.COLOR_BGR2HSV)[..., 2].astype(float)
dark_side = {}
for sgn in (-1, 1):
    sel = wall & (sgn * (fc[:, 1] - smid) > 0) & (np.abs(fc[:, 0]) < 0.35 * np.ptp(L[:, 0]))
    pix = np.isin(fid, np.nonzero(sel)[0]); dark_side[sgn] = V[pix].mean() if pix.any() else 255
rail_sgn = min(dark_side, key=dark_side.get)
print(f'rail on the {"+" if rail_sgn > 0 else "-"}side (mean brightness {dark_side[rail_sgn]:.0f} vs {dark_side[-rail_sgn]:.0f})')
half_w = np.ptp(L[:, 1]) / 2
rail = (fn[:, 2] > -0.7) & (rail_sgn * (fc[:, 1] - smid) > 0.8 * half_w) & (fc[:, 2] < -1.0)
raised = (fc[:, 2] > a.raised_mm) & (fn[:, 2] > -0.2)
cls = np.where(raised, 0, np.where(rail, 2, 1))       # 0 photo, 1 shell, 2 rail
print(f'faces: {np.mean(cls == 0):.1%} controls (photo), {np.mean(cls == 1):.1%} shell, {np.mean(cls == 2):.1%} rail')

shell = np.array([int(x) for x in a.shell_rgb.split(',')])[::-1]
railc = np.array([int(x) for x in a.rail_rgb.split(',')])[::-1]
# every atlas pixel takes the class of the nearest face (no unlabelled gaps -> no seams)
lab = fid >= 0
idx = cv2.distanceTransformWithLabels((~lab).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)[1]
ys, xs = np.nonzero(lab); near = np.zeros(idx.max() + 1, np.int64); near[idx[ys, xs]] = fid[ys, xs]
fid_full = near[idx]
cmap = cls[fid_full]
out = np.empty_like(atlas)
out[cmap == 1] = shell; out[cmap == 2] = railc
# controls: photo pixels that are dark; anything lighter (powder, blue bleed) -> the controls' own median grey
ctl = cmap == 0
hsv = cv2.cvtColor(atlas, cv2.COLOR_BGR2HSV)
good = ctl & lab & (hsv[..., 2] < 95)
ctl_col = np.median(atlas[good], 0) if good.any() else np.array([45, 45, 45])
o2 = atlas.copy(); o2[ctl & ~good] = ctl_col
out[ctl] = o2[ctl]
out = cv2.GaussianBlur(out, (3, 3), 0)
cv2.imwrite(a.out, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
print('wrote', a.out)
