"""Low-memory fusion of OpenMVS depth maps (.dmap) into a coloured point cloud, keeping only points inside
the ROI box. Used when DensifyPointCloud's own fusion runs out of RAM.
Each map is back-projected, cropped to the ROI, averaged on a voxel grid; then voxels seen by >= MIN_VIEWS maps are kept.
Usage: python3 fuse_dmaps.py DENSE_DIR ROI_JSON OUT_PLY [--voxel 0.004] [--min-views 3]"""
import sys, os, glob, struct, json, argparse
import numpy as np, trimesh
from PIL import Image

ap = argparse.ArgumentParser(); ap.add_argument('dense'); ap.add_argument('roi'); ap.add_argument('out')
ap.add_argument('--voxel', type=float, default=0.004); ap.add_argument('--min-views', type=int, default=3)
a = ap.parse_args()
roi = json.load(open(a.roi))
n = np.array(roi['table_normal']); p0 = np.array(roi['table_point'])
ax = np.array(roi['axis']); sd = np.cross(n, ax); c = np.array(roi['center'])
t0, t1 = roi['t_range']; s0, s1 = roi['s_range']; hmax = 1.3 * roi['height']
B = np.stack([ax, sd, n])           # world -> local rows

def read_dmap(f):
    b = open(f, 'rb').read()
    _, typ, _ = struct.unpack('<HBB', b[:4]); iw, ih, dw, dh = struct.unpack('<4I', b[4:20])
    o = 28; L = struct.unpack('<H', b[o:o + 2])[0]; o += 2; name = b[o:o + L].decode(); o += L
    k = struct.unpack('<I', b[o:o + 4])[0]; o += 4 + 4 * k
    K = np.frombuffer(b[o:o + 72], '<f8').reshape(3, 3); o += 72
    R = np.frombuffer(b[o:o + 72], '<f8').reshape(3, 3); o += 72
    C = np.frombuffer(b[o:o + 24], '<f8'); o += 24
    D = np.frombuffer(b[o:o + 4 * dw * dh], '<f4').reshape(dh, dw)
    return name, K, R, C, D

keys_all, sum_all, col_all = [], [], []
files = sorted(glob.glob(os.path.join(a.dense, 'depth*.dmap')))
for i, f in enumerate(files):
    try:
        name, K, R, C, D = read_dmap(f)
    except Exception as e:
        print('skip', f, e); continue
    v, u = np.nonzero(D > 0)
    z = D[v, u].astype(np.float64)
    rays = np.linalg.solve(K, np.vstack([u, v, np.ones_like(u)]).astype(np.float64))
    Xw = C + (R.T @ (rays * z)).T
    Lc = (Xw - c) @ B.T
    h = (Xw - p0) @ n
    keep = (Lc[:, 0] > t0) & (Lc[:, 0] < t1) & (Lc[:, 1] > s0) & (Lc[:, 1] < s1) & (h > -0.1 * hmax) & (h < hmax)
    if not keep.any(): continue
    Xw, u, v = Xw[keep], u[keep], v[keep]
    img = np.asarray(Image.open(os.path.join(a.dense, name)).convert('RGB'))
    sy, sx = img.shape[0] / D.shape[0], img.shape[1] / D.shape[1]
    col = img[np.minimum((v * sy).astype(int), img.shape[0] - 1), np.minimum((u * sx).astype(int), img.shape[1] - 1)]
    key = np.floor(Xw / a.voxel).astype(np.int64)
    k1 = (key[:, 0] + 2**20) * 2**42 + (key[:, 1] + 2**20) * 2**21 + (key[:, 2] + 2**20)
    uk, inv = np.unique(k1, return_inverse=True)
    cnt = np.bincount(inv)
    xs = np.stack([np.bincount(inv, Xw[:, j]) for j in range(3)], 1) / cnt[:, None]
    cs = np.stack([np.bincount(inv, col[:, j].astype(float)) for j in range(3)], 1) / cnt[:, None]
    keys_all.append(uk); sum_all.append(xs.astype(np.float32)); col_all.append(cs.astype(np.float32))
    if i % 25 == 0: print(f'{i + 1}/{len(files)} maps, {keep.sum()} pts in ROI -> {len(uk)} voxels', flush=True)

K = np.concatenate(keys_all); Xs = np.concatenate(sum_all); Cs = np.concatenate(col_all)
del keys_all, sum_all, col_all
uk, inv = np.unique(K, return_inverse=True)
views = np.bincount(inv)
X = np.stack([np.bincount(inv, Xs[:, j]) for j in range(3)], 1) / views[:, None]
Col = np.stack([np.bincount(inv, Cs[:, j]) for j in range(3)], 1) / views[:, None]
ok = views >= a.min_views
print(f'{len(uk)} voxels, {ok.sum()} seen in >= {a.min_views} maps')
trimesh.PointCloud(X[ok], colors=np.c_[Col[ok], np.full(ok.sum(), 255)].astype(np.uint8)).export(a.out)
