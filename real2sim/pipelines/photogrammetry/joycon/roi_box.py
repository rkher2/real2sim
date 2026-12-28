"""Find the Joy-Con in COLMAP's sparse points (blue points raised above the blanket), wrap it in an
oriented box, undistort the photos for OpenMVS, and write a mask per photo by projecting the box.
Usage: python3 roi_box.py SPARSE_MODEL_DIR IMAGES_DIR DENSE_DIR
Masks: DENSE_DIR/images/<sub>/<name>.mask.png (255 = object region, 0 = ignore)."""
import sys, os, json
import numpy as np, cv2, pycolmap
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree

sparse, images, dense = sys.argv[1:4]
rec = pycolmap.Reconstruction(sparse)
ids = list(rec.points3D.keys())
X = np.array([rec.points3D[i].xyz for i in ids])
C = np.array([rec.points3D[i].color for i in ids], np.uint8)
print(f'{len(X)} sparse points, {rec.num_reg_images()} photos placed')

# 1. support plane (the blanket) by RANSAC
rng = np.random.default_rng(0)
unit = np.median(cKDTree(X).query(X, k=2)[0][:, 1])
best = None
for _ in range(4000):
    s = X[rng.choice(len(X), 3, replace=False)]
    n = np.cross(s[1] - s[0], s[2] - s[0]); nl = np.linalg.norm(n)
    if nl < 1e-12: continue
    n /= nl
    inl = np.abs((X - s[0]) @ n) < 3 * unit
    if best is None or inl.sum() > best[0]: best = (inl.sum(), n, s[0])
_, n_up, p0 = best
cams = np.array([im.projection_center() for im in rec.images.values()])
if np.mean((cams - p0) @ n_up) < 0: n_up = -n_up
# refine plane by least squares on inliers
h = (X - p0) @ n_up; inl = np.abs(h) < 3 * unit
c0 = X[inl].mean(0); _, _, vt = np.linalg.svd(X[inl] - c0, full_matrices=False)
n2 = vt[2] if vt[2] @ n_up > 0 else -vt[2]; n_up, p0 = n2, c0
height = (X - p0) @ n_up
print(f'plane: {inl.sum()} inliers (tol {3 * unit:.4f})')

# 2. the Joy-Con: largest cluster of saturated blue points above the plane
hsv = cv2.cvtColor(C.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
blue = (hsv[:, 0] >= 85) & (hsv[:, 0] <= 115) & (hsv[:, 1] >= 90) & (hsv[:, 2] >= 60)
cand = blue & (height > 5 * unit)
Y = X[cand]
lab = fcluster(linkage(Y, 'single'), t=8 * unit, criterion='distance')
P = Y[lab == np.bincount(lab).argmax()]
H = np.percentile((P - p0) @ n_up, 98)               # body height above the blanket
print(f'blue points {blue.sum()}, cluster {len(P)}, height {H:.4f} units')

def frame(P):
    c = P.mean(0); Q = P - c; Q = Q - np.outer(Q @ n_up, n_up)
    _, _, vt = np.linalg.svd(Q, full_matrices=False)
    ax = vt[0] - (vt[0] @ n_up) * n_up; ax /= np.linalg.norm(ax)
    return c, ax, np.cross(n_up, ax)
c, ax, sd = frame(P)
# 3. footprint from the blue shell (the blanket's ribs stand up to ~0.1 units, so "raised" points are unreliable here).
#    Margins cover the black rail on one long side and the stick/buttons on top.
d = P - c; tlo, thi = np.percentile(d @ ax, [0.5, 99.5]); slo, shi = np.percentile(d @ sd, [0.5, 99.5])
Ltot, Wtot = thi - tlo, shi - slo
Hmax = np.percentile((P - p0) @ n_up, 99.5)
print(f'blue shell: L {Ltot:.4f}  W {Wtot:.4f}  top {Hmax:.4f} units; L/W {Ltot / Wtot:.2f} (Joy-Con 102/35.9 = 2.84)')
tlo, thi = tlo - 0.06 * Ltot, thi + 0.06 * Ltot
slo, shi = slo - 0.25 * Wtot, shi + 0.25 * Wtot
# 4. ROI box: from just below the plane to 1.3x the top
m = 0.0
corners = []
for tt in (tlo - m, thi + m):
    for ss in (slo - m, shi + m):
        for hh in (-0.15 * Hmax, 1.3 * Hmax):
            corners.append(c + tt * ax + ss * sd + (hh - (c - p0) @ n_up) * n_up)
corners = np.array(corners)
roi = dict(center=c.tolist(), axis=ax.tolist(), side=sd.tolist(), table_normal=n_up.tolist(),
           table_point=p0.tolist(), unit=float(unit), t_range=[float(tlo), float(thi)],
           s_range=[float(slo), float(shi)], height=float(Hmax), corners=corners.tolist())
os.makedirs(dense, exist_ok=True)
json.dump(roi, open(os.path.join(dense, 'roi.json'), 'w'), indent=1)

# 5. undistort + masks
if not os.path.exists(os.path.join(dense, 'sparse')):
    pycolmap.undistort_images(dense, sparse, images)
urec = pycolmap.Reconstruction(os.path.join(dense, 'sparse'))
# dense samples on the box faces so the hull is right even when partly behind the camera
g = np.linspace(0, 1, 12)
S = []
for i in range(8):
    for j in range(8):
        if bin(i ^ j).count('1') == 1:
            S += [corners[i] * (1 - a) + corners[j] * a for a in g]
S = np.array(S)
cover = []
for im in urec.images.values():
    cam = urec.cameras[im.camera_id]; w2c = im.cam_from_world()
    Xc = (w2c.rotation.matrix() @ S.T).T + w2c.translation
    front = Xc[:, 2] > 1e-6
    msk = np.zeros((cam.height, cam.width), np.uint8)
    if front.sum() >= 3:
        uv = np.asarray(cam.img_from_cam(Xc[front]))[:, :2]
        uv = np.clip(uv, -4 * cam.width, 5 * cam.width)
        cv2.fillConvexPoly(msk, cv2.convexHull(np.round(uv).astype(np.int32)), 255)
    if not front.all(): msk[:] = 255            # box straddles the camera: keep everything
    cv2.imwrite(os.path.splitext(os.path.join(dense, 'images', im.name))[0] + '.mask.png', msk)
    cover.append(msk.mean() / 255)
print(f'masks for {len(cover)} photos; region covers {100 * np.mean(cover):.1f}% of a photo on average')
