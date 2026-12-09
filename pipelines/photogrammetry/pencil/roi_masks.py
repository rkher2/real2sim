"""Find the pencil in COLMAP's sparse 3D points (a line of yellow points), wrap it in a capsule-shaped
region of interest, undistort the photos for OpenMVS, and write a mask for every photo by projecting
that region into it.
Usage: python3 roi_masks.py SPARSE_MODEL_DIR IMAGES_DIR DENSE_DIR
Masks: DENSE_DIR/images/<sub>/<name>.mask.png next to each image (255 = pencil region, 0 = ignore)."""
import sys, os, json
import numpy as np
import cv2
import pycolmap
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree

sparse, images, dense = sys.argv[1:4]
rec = pycolmap.Reconstruction(sparse)
ids = list(rec.points3D.keys())
X = np.array([rec.points3D[i].xyz for i in ids])
C = np.array([rec.points3D[i].color for i in ids], np.uint8)
print(f'{len(X)} sparse points, {rec.num_reg_images()} photos placed')

# 1. table plane (RANSAC on all points)
rng = np.random.default_rng(0)
nn = cKDTree(X).query(X, k=2)[0][:, 1]
unit = np.median(nn)
best = None
for _ in range(3000):
    s = X[rng.choice(len(X), 3, replace=False)]
    n = np.cross(s[1] - s[0], s[2] - s[0]); nl = np.linalg.norm(n)
    if nl < 1e-12: continue
    n /= nl
    inl = np.abs((X - s[0]) @ n) < 3 * unit
    if best is None or inl.sum() > best[0]:
        best = (inl.sum(), n, s[0])
_, n_up, p0 = best
# orient the normal toward the cameras
cams = np.array([im.projection_center() for im in rec.images.values()])
if np.mean((cams - p0) @ n_up) < 0:
    n_up = -n_up
print(f'table plane: {best[0]} of {len(X)} points within {3 * unit:.4f} units')

# 2. pencil = largest cluster of saturated-yellow points above the table
hsv = cv2.cvtColor(C.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
yellow = (hsv[:, 0] >= 15) & (hsv[:, 0] <= 35) & (hsv[:, 1] >= 100) & (hsv[:, 2] >= 80)
height = (X - p0) @ n_up
Y = X[yellow & (height > -2 * unit)]
print(f'yellow points: {len(Y)}')
Z = linkage(Y, 'single')
lab = fcluster(Z, t=8 * unit, criterion='distance')
big = np.bincount(lab).argmax()
P = Y[lab == big]
c = P.mean(0)
_, _, vt = np.linalg.svd(P - c)
axis = vt[0]
# Yellow points give the direction, but shaded paint reads brown, so they miss part of the pencil.
# The full extent comes from height instead: the pencil is the only thing raised off the flat table.
D = np.percentile(height[yellow], 95)                      # ~ pencil diameter (it lies on the table)
axis = axis - (axis @ n_up) * n_up; axis /= np.linalg.norm(axis)
for _ in range(3):
    d = X - c; t = d @ axis
    side = np.linalg.norm(d - np.outer(t, axis) - np.outer(d @ n_up, n_up), axis=1)
    cand = (height > 0.25 * D) & (height < 1.3 * D) & (side < 1.0 * D)
    lo, hi = np.percentile(t[cand], [0.5, 99.5])
    sel = cand & (t > lo) & (t < hi)
    c = X[sel].mean(0)
    _, _, vt = np.linalg.svd(X[sel] - c)
    axis = vt[0] - (vt[0] @ n_up) * n_up; axis /= np.linalg.norm(axis)
d = X - c; t = d @ axis
side = np.linalg.norm(d - np.outer(t, axis) - np.outer(d @ n_up, n_up), axis=1)
cand = (height > 0.25 * D) & (height < 1.3 * D) & (side < 1.0 * D)
lo, hi = np.percentile(t[cand], [0.5, 99.5])
L, r = hi - lo, D / 2
print(f'pencil: {cand.sum()} raised points, length {L:.4f} units, diameter {D:.4f} units, '
      f'length/diameter {L / D:.1f} (a real pencil is ~25-30)')

# 3. region of interest: capsule along the pencil, a little past both ends, radius = one diameter
ext = 0.04 * L
a_pt, b_pt = c + (lo - ext) * axis, c + (hi + ext) * axis
R = 1.0 * D
roi = dict(a=a_pt.tolist(), b=b_pt.tolist(), radius=float(R), axis=axis.tolist(),
           table_normal=n_up.tolist(), table_point=p0.tolist(), unit=float(unit),
           painted_length=float(L), body_radius=float(r))
os.makedirs(dense, exist_ok=True)
json.dump(roi, open(os.path.join(dense, 'roi.json'), 'w'), indent=1)

# 4. undistort for OpenMVS
if not os.path.exists(os.path.join(dense, 'sparse')):
    pycolmap.undistort_images(dense, sparse, images)
urec = pycolmap.Reconstruction(os.path.join(dense, 'sparse'))

# 5. masks: project samples of the capsule into every undistorted photo and fill their hull
u = np.cross(axis, [0, 0, 1.0]);  u = u if np.linalg.norm(u) > 1e-6 else np.cross(axis, [0, 1.0, 0])
u /= np.linalg.norm(u); v = np.cross(axis, u)
ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
ring = np.outer(np.cos(ang), u) + np.outer(np.sin(ang), v)
samples = [p + R * ring for p in np.linspace(a_pt, b_pt, 40)]
for end, sgn in ((a_pt, -1), (b_pt, 1)):                       # hemispherical caps
    for phi in np.linspace(0.2, np.pi / 2, 6):
        samples.append(end + R * (np.cos(phi) * ring + sgn * np.sin(phi) * axis))
S = np.vstack(samples)
cover = []
for im in urec.images.values():
    cam = urec.cameras[im.camera_id]
    w2c = im.cam_from_world()
    Xc = (w2c.rotation.matrix() @ S.T).T + w2c.translation
    front = Xc[:, 2] > 1e-6
    m = np.zeros((cam.height, cam.width), np.uint8)
    if front.sum() >= 3:
        uv = cam.img_from_cam(Xc[front]) if hasattr(cam, 'img_from_cam') else \
            np.array([cam.img_from_cam(x) for x in Xc[front]])
        uv = np.asarray(uv)[:, :2]
        hull = cv2.convexHull(np.round(uv).astype(np.int32))
        cv2.fillConvexPoly(m, hull, 255)
    base = os.path.splitext(os.path.join(dense, 'images', im.name))[0]
    cv2.imwrite(base + '.mask.png', m)
    cover.append(m.mean() / 255)
print(f'masks written for {len(cover)} photos; region covers {100 * np.mean(cover):.1f}% of a photo on average')
