"""Watertight Joy-Con solid from the fused dense cloud.
The photos only see the top (face) and upper sides; the back sank into a soft blanket and is not visible.
So: frame = the Joy-Con's own face plane (robust plane fit to the blue face). Top surface z(x, y) = what the
cameras saw; walls go straight down; the back is a flat plane parallel to the face at the spec body
thickness (Joy-Con (L): 13.9 mm, after scaling the scan to the 102 mm spec length).
Usage: python3 joycon_solid.py FUSED_PLY ROI_JSON OUT_DIR [--length-mm 102 --thickness-mm 13.9]
Writes OUT_DIR/joycon_solid_world.ply (scene units, COLMAP frame, for texturing) and frame.json."""
import json, argparse, os
import numpy as np, cv2, trimesh
from scipy import ndimage
from skimage import measure

ap = argparse.ArgumentParser(); ap.add_argument('ply'); ap.add_argument('roi'); ap.add_argument('out')
ap.add_argument('--length-mm', type=float, default=102.0); ap.add_argument('--width-mm', type=float, default=35.9)
ap.add_argument('--thickness-mm', type=float, default=13.9)
ap.add_argument('--cell', type=float, default=0.004)
ap.add_argument('--carve', default=None, help='undistorted dense dir (sparse/ + images/) to trim the outline with photo votes')
ap.add_argument('--flat-mm', type=float, default=0.0, help='snap the face to its plane where within this many mm (0 = off)')
ap.add_argument('--top-pct', type=float, default=0.5)
ap.add_argument('--fp-z', type=float, default=-0.10); ap.add_argument('--fp-density', type=float, default=0.5)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
roi = json.load(open(a.roi))
n0 = np.array(roi['table_normal']); p0 = np.array(roi['table_point'])
ax0 = np.array(roi['axis']); c0 = np.array(roi['center'])
pc = trimesh.load(a.ply); X = np.asarray(pc.vertices); C = np.asarray(pc.colors)[:, :3].astype(np.uint8)
hsv = cv2.cvtColor(C.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
blue = (hsv[:, 0] >= 85) & (hsv[:, 0] <= 115) & (hsv[:, 1] >= 80)
dark = hsv[:, 2] < 75
powder = (hsv[:, 1] < 45) & (hsv[:, 2] > 175)

# 1. face plane: RANSAC on blue points well above the blanket
hb = (X - p0) @ n0
B = X[blue & (hb > 0.1)]
rng = np.random.default_rng(0); best = None
for _ in range(3000):
    s = B[rng.choice(len(B), 3, replace=False)]
    nn = np.cross(s[1] - s[0], s[2] - s[0]); nl = np.linalg.norm(nn)
    if nl < 1e-12: continue
    nn /= nl; nn = nn if nn @ n0 > 0 else -nn
    if nn @ n0 < 0.9: continue
    k = (np.abs((B - s[0]) @ nn) < 0.006).sum()
    if best is None or k > best[0]: best = (k, nn, s[0])
_, fn, fp = best
inl = np.abs((B - fp) @ fn) < 0.006
fp = B[inl].mean(0); _, _, vt = np.linalg.svd(B[inl] - fp, full_matrices=False)
fn = vt[2] if vt[2] @ n0 > 0 else -vt[2]
ax = ax0 - (ax0 @ fn) * fn; ax /= np.linalg.norm(ax); sd = np.cross(fn, ax)
print(f'face plane from {inl.sum()} points; tilted {np.degrees(np.arccos(fn @ n0)):.1f} deg from the blanket')

# 2. local frame: z = height above the face plane
d = X - fp; L = np.c_[d @ ax, d @ sd, d @ fn]
obj = (blue | dark | powder) & (L[:, 2] > -0.16) & (L[:, 2] < 0.35)
P = L[obj]
cell = a.cell
lo = P[:, :2].min(0) - 8 * cell
nx, ny = np.ceil((P[:, :2].max(0) + 8 * cell - lo) / cell).astype(int)
ij = np.floor((P[:, :2] - lo) / cell).astype(int)
key = ij[:, 0] * ny + ij[:, 1]
order = np.lexsort((P[:, 2], key)); ks = key[order]; zs = P[order, 2]
uk, start, cnt = np.unique(ks, return_index=True, return_counts=True)
top = np.full(nx * ny, np.nan); top[uk] = zs[start + np.floor(a.top_pct * (cnt - 1)).astype(int)]
top = top.reshape(nx, ny)
# footprint from the upper walls only (z > -0.10): lower down, the dark rail and shadowed blanket smear outward
up_ = P[:, 2] > a.fp_z
cm = np.bincount(key[up_], minlength=nx * ny).reshape(nx, ny).astype(float)
dark_obj = dark[obj]
darkfrac = (np.bincount(key, weights=dark_obj.astype(float), minlength=nx * ny) /
            np.maximum(np.bincount(key, minlength=nx * ny), 1)).reshape(nx, ny)
dens = ndimage.gaussian_filter(cm, 2.0)
fpm = dens > a.fp_density * np.median(dens[dens > 0.1 * dens.max()])
fpm = ndimage.binary_fill_holes(ndimage.binary_closing(fpm, iterations=3))
lab, _ = ndimage.label(fpm); fpm = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
fpm = ndimage.binary_opening(fpm, iterations=3)
fpm = ndimage.gaussian_filter(fpm.astype(float), 2.5) > 0.5

# 3. optional: trim the outline where near-overhead photos see blanket at that spot
def classify(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(int)
    H_, S_, V_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    beige = (H_ >= 8) & (H_ <= 35) & (S_ >= 22) & (S_ <= 95) & (V_ >= 95)
    objc = ((H_ >= 80) & (H_ <= 125) & (S_ >= 60)) | (V_ < 70)
    return beige, objc
if a.carve:
    import pycolmap
    ur = pycolmap.Reconstruction(os.path.join(a.carve, 'sparse'))
    dist = ndimage.distance_transform_edt(fpm) * cell
    band = fpm & (dist < 0.12)
    bi, bj = np.nonzero(band)
    known0 = np.isfinite(top)
    idx0 = ndimage.distance_transform_edt(~known0, return_distances=False, return_indices=True)
    zt = top[idx0[0], idx0[1]][bi, bj]
    Lp = np.c_[lo[0] + (bi + 0.5) * cell, lo[1] + (bj + 0.5) * cell, np.maximum(zt, -0.05)]
    Wp = fp + np.outer(Lp[:, 0], ax) + np.outer(Lp[:, 1], sd) + np.outer(Lp[:, 2], fn)
    out_v = np.zeros(len(Wp)); in_v = np.zeros(len(Wp)); used = 0
    for im in ur.images.values():
        Cc = im.projection_center(); view = (fp - Cc); view /= np.linalg.norm(view)
        if -view @ fn < np.cos(np.radians(35)): continue
        cam = ur.cameras[im.camera_id]; w2c = im.cam_from_world()
        Xc = (w2c.rotation.matrix() @ Wp.T).T + w2c.translation
        uv = np.asarray(cam.img_from_cam(Xc))[:, :2]
        ok = (Xc[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < cam.width - 1) & (uv[:, 1] < cam.height - 1)
        img = cv2.imread(os.path.join(a.carve, 'images', im.name))
        img = cv2.GaussianBlur(img, (5, 5), 0)
        bg, ob = classify(img)
        u = uv[ok, 0].astype(int); v = uv[ok, 1].astype(int)
        out_v[ok] += bg[v, u]; in_v[ok] += ob[v, u]; used += 1
    frac = out_v / np.maximum(out_v + in_v, 1)
    cut = (frac > 0.5) & (out_v + in_v >= 5)
    print(f'outline trim: {used} near-overhead photos voted; {cut.sum()} of {len(cut)} rim cells look like blanket -> removed')
    fpm[bi[cut], bj[cut]] = False
    fpm = ndimage.binary_opening(fpm, iterations=2)
    lab, _ = ndimage.label(fpm); fpm = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    fpm = ndimage.binary_fill_holes(fpm)
    fpm = ndimage.gaussian_filter(fpm.astype(float), 4.0) > 0.5   # smooth outline (sigma ~1.7 mm)

# 3b. scale from the footprint length (along the long axis)
xs = np.nonzero(fpm.any(1))[0]; ys = np.nonzero(fpm.any(0))[0]
Lu = (xs.max() - xs.min() + 1) * cell; Wu = (ys.max() - ys.min() + 1) * cell
upm = Lu / a.length_mm                        # scene units per mm
T = a.thickness_mm * upm
print(f'footprint {Lu:.4f} x {Wu:.4f} units -> scale {1 / upm:.2f} mm/unit; '
      f'width {Wu / upm:.1f} mm (spec {a.width_mm}), back placed {a.thickness_mm} mm below the face')

# 4. top surface: fill gaps, denoise; walls down to the back plane z = -T
known = np.isfinite(top) & fpm
idx = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
topf = top[idx[0], idx[1]]
topf = ndimage.median_filter(topf, size=5); topf = ndimage.gaussian_filter(topf, 0.8)
if a.flat_mm > 0:
    # refit the face plane on the surface itself (robust: iteratively keep cells close to the plane)
    gi, gj = np.nonzero(fpm & (ndimage.distance_transform_edt(fpm) * cell > 0.06))
    gx, gy, gz = lo[0] + gi * cell, lo[1] + gj * cell, topf[gi, gj]
    keep = np.ones(len(gz), bool)
    for tol_k in (0.08, 0.04, 0.02, 0.015):
        A_ = np.c_[gx[keep], gy[keep], np.ones(keep.sum())]
        coef = np.linalg.lstsq(A_, gz[keep], rcond=None)[0]
        res = gz - (coef[0] * gx + coef[1] * gy + coef[2]); keep = np.abs(res) < tol_k
    GX, GY = np.meshgrid(lo[0] + np.arange(nx) * cell, lo[1] + np.arange(ny) * cell, indexing='ij')
    topf = topf - (coef[0] * GX + coef[1] * GY + coef[2])
    print(f'face plane refit on {keep.sum()} cells: offset {coef[2] / upm:.2f} mm, tilt {np.degrees(np.arctan(np.hypot(*coef[:2]))):.2f} deg')
    # the Joy-Con face is a flat plate: noise within +-flat_mm of the plane is snapped to it; stick/buttons
    # (which stand clearly above or sit clearly below) are kept, with a smooth blend between the two
    tol = a.flat_mm * upm
    w = np.clip((np.abs(topf) - tol) / tol, 0, 1)
    # controls (stick, buttons) are black: keep their measured shape; the blue shell is the flat plate
    controls = ndimage.binary_opening(ndimage.gaussian_filter(darkfrac, 1.0) > 0.45, iterations=1)
    controls = ndimage.binary_dilation(controls, iterations=2) & (ndimage.distance_transform_edt(fpm) * cell > 0.05)
    lab_c, nc = ndimage.label(controls)
    print(f'controls kept as scanned: {nc} black regions')
    w = np.maximum(w * 0, controls.astype(float))
    w = np.maximum(w, (np.abs(topf) > 3 * tol) & ~controls & (ndimage.distance_transform_edt(fpm) * cell < 0.12))  # keep the rounded rim
    w = ndimage.gaussian_filter(w.astype(float), 1.2)
    # rounded rim: one consistent edge profile (height vs distance from the outline), per long side,
    # instead of the noisy per-cell heights that made the top edge wavy
    dist_e = ndimage.distance_transform_edt(fpm) * cell
    rimband = fpm & (dist_e < 0.12) & ~controls
    GJ = np.broadcast_to(np.arange(ny)[None, :], (nx, ny)); sidehalf = GJ > np.median(np.nonzero(fpm)[1])
    bins = np.linspace(0, 0.12, 16); prof_top = topf.copy()
    for sh in (False, True):
        sel = rimband & (sidehalf == sh)
        b = np.digitize(dist_e[sel], bins)
        med = np.array([np.median(topf[sel][b == k]) if (b == k).sum() > 20 else np.nan for k in range(len(bins) + 1)])
        med = np.maximum.accumulate(np.nan_to_num(med, nan=-1e9)) ; med[med < -1e8] = np.nan
        med = np.minimum(np.nan_to_num(med, nan=0), 0)
        prof_top[sel] = np.interp(dist_e[sel], np.r_[bins, 1.0], np.r_[med[1:], 0][:len(bins) + 1])
    topf = np.where(rimband, prof_top, topf)
    rough = np.std(topf[fpm & (np.abs(topf) < tol)]) / upm
    topf = w * topf
    print(f'face flattening: {100 * (fpm & (w < 0.5)).sum() / fpm.sum():.0f}% of the top snapped to the face plane '
          f'(noise there was {rough:.2f} mm RMS)')
topf = np.maximum(topf, -T + 2 * cell)
nz = int(np.ceil((topf[fpm].max() + T) / cell)) + 4
zc = -T + (np.arange(nz) - 1.5) * cell
vol = (fpm[:, :, None] & (zc[None, None, :] <= topf[:, :, None]) & (zc[None, None, :] >= -T)).astype(np.float32)
vol = ndimage.gaussian_filter(np.pad(vol, 3), 1.0)
v, f, _, _ = measure.marching_cubes(vol, 0.5)
v = (v - 3) * cell; v[:, 0] += lo[0]; v[:, 1] += lo[1]; v[:, 2] += -T - 1.5 * cell
m = trimesh.Trimesh(v, f[:, ::-1], process=True)
if m.volume < 0: m.invert()
trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=15)   # removes voxel stair-steps on the walls
if len(m.faces) > 100000:
    md = m.simplify_quadric_decimation(face_count=100000)
    md.merge_vertices(); trimesh.repair.fill_holes(md)
    if md.is_watertight: m = md
ext = (m.bounds[1] - m.bounds[0]) / upm
print(f'solid: {len(m.faces)} faces, watertight {m.is_watertight}, {ext.round(1)} mm, '
      f'volume {m.volume / upm**3 / 1000:.1f} cm^3')
W = fp + np.outer(m.vertices[:, 0], ax) + np.outer(m.vertices[:, 1], sd) + np.outer(m.vertices[:, 2], fn)
trimesh.Trimesh(W, m.faces, process=False).export(os.path.join(a.out, 'joycon_solid_world.ply'))
json.dump(dict(origin=fp.tolist(), axis=ax.tolist(), side=sd.tolist(), up=fn.tolist(), back_offset=float(-T),
               units_per_mm=float(upm), footprint_mm=[Lu / upm, Wu / upm]),
          open(os.path.join(a.out, 'frame.json'), 'w'), indent=1)
np.save(os.path.join(a.out, 'topf.npy'), np.where(fpm, topf, np.nan) / upm)
json.dump(dict(lo=lo.tolist(), cell=cell, nx=int(nx), ny=int(ny)), open(os.path.join(a.out, 'grid.json'), 'w'))
