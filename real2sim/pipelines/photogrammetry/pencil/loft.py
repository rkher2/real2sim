"""Sealed solid from a scanned elongated object whose cross-sections are convex (pencil, pen, rod):
slice the scanned surface points along the object's axis, wrap each slice in its convex outline,
and connect the slices. The hidden underside (resting on the table) is bounded by the table plane.
Usage: python3 loft.py SCAN_MESH ROI_JSON PLANE_JSON OUT.ply [--slices 240] [--angles 48]"""
import json, argparse
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.ndimage import median_filter

p = argparse.ArgumentParser()
p.add_argument('mesh'); p.add_argument('roi'); p.add_argument('plane'); p.add_argument('out')
p.add_argument('--slices', type=int, default=240); p.add_argument('--angles', type=int, default=48)
a = p.parse_args()
roi = json.load(open(a.roi)); pl = json.load(open(a.plane))
n = np.array(pl['table_normal']); p0 = np.array(pl['table_point'])
ax = np.array(roi['axis']); ax = ax - (ax @ n) * n; ax /= np.linalg.norm(ax)
sd = np.cross(n, ax)
c = (np.array(roi['a']) + np.array(roi['b'])) / 2

m = trimesh.load(a.mesh, process=False)
V = np.asarray(m.vertices)
h = (V - p0) @ n
V = V[h > 1e-6]; h = h[h > 1e-6]                          # scanned points only (no added bottom)
t = (V - c) @ ax; s = (V - c) @ sd
body = np.percentile(h, 99)
lo, hi = np.percentile(t, [0.1, 99.9])
edges = np.linspace(lo, hi, a.slices + 1)
K = a.angles
ang = np.linspace(0, 2 * np.pi, K, endpoint=False)
dirs = np.c_[np.cos(ang), np.sin(ang)]

def ray_hull(hpts, ctr):
    """distance from ctr to the convex polygon hpts along each direction"""
    r = np.full(K, np.nan)
    P = hpts - ctr
    for i, d in enumerate(dirs):
        best = np.inf
        for j in range(len(P)):
            p1, p2 = P[j], P[(j + 1) % len(P)]
            e = p2 - p1
            den = d[0] * (-e[1]) - d[1] * (-e[0])
            if abs(den) < 1e-15: continue
            # solve u*d = p1 + w*e
            u = (p1[0] * (-e[1]) - p1[1] * (-e[0])) / den
            w = (d[0] * p1[1] - d[1] * p1[0]) / den
            if u > 0 and -1e-9 <= w <= 1 + 1e-9:
                best = min(best, u)
        r[i] = best if np.isfinite(best) else np.nan
    return r

rings, centres, tmid = [], [], []
for i in range(a.slices):
    b = (t >= edges[i]) & (t < edges[i + 1])
    if b.sum() < 15:
        continue
    Q = np.c_[s[b], h[b]]
    # drop stray points far from the slice's bulk
    med = np.median(Q, 0); dd = np.linalg.norm(Q - med, axis=1)
    Q = Q[dd < 1.6 * np.percentile(dd, 90) + 1e-9]
    # the underside rests on the table: project the lowest band of points onto the table plane
    low = Q[:, 1] < 0.2 * body
    Q = np.vstack([Q, np.c_[Q[low, 0], np.zeros(low.sum())]])
    if len(Q) < 4:
        continue
    try:
        hull = ConvexHull(Q)
    except Exception:
        continue
    hp = Q[hull.vertices]
    ctr = hp.mean(0)
    r = ray_hull(hp, ctr)
    if np.isnan(r).any():
        continue
    rings.append(r); centres.append(ctr); tmid.append((edges[i] + edges[i + 1]) / 2)
R = np.array(rings); Cc = np.array(centres); T = np.array(tmid)
R = median_filter(R, size=(3, 1), mode='nearest')            # light smoothing along the length
Cc = median_filter(Cc, size=(3, 1), mode='nearest')
print(f'{len(R)} of {a.slices} slices used; length {T[-1] - T[0]:.4f} units; body height {body:.4f}')

# vertices: ring j, angle k -> world point
Vout = []
for j in range(len(R)):
    for k in range(K):
        x2 = Cc[j] + R[j, k] * dirs[k]
        x2[1] = max(x2[1], 0.0)                               # never below the table
        Vout.append(c + T[j] * ax + x2[0] * sd + x2[1] * n + p0 @ n * 0 + (p0 - c) @ n * n)
Vout = np.array(Vout)
F = []
for j in range(len(R) - 1):
    for k in range(K):
        a0, a1 = j * K + k, j * K + (k + 1) % K
        b0, b1 = (j + 1) * K + k, (j + 1) * K + (k + 1) % K
        F += [[a0, a1, b1], [a0, b1, b0]]
for j, sgn in ((0, -1), (len(R) - 1, 1)):                     # end caps
    ci = len(Vout); Vout = np.vstack([Vout, Vout[j * K:(j + 1) * K].mean(0)])
    for k in range(K):
        q0, q1 = j * K + k, j * K + (k + 1) % K
        F.append([q0, ci, q1] if sgn < 0 else [q1, ci, q0])
out = trimesh.Trimesh(Vout, np.array(F), process=True)
trimesh.repair.fix_normals(out)
print(f'solid: {len(out.faces):,} faces, watertight {out.is_watertight}, volume {out.volume:.5f} units^3')
out.export(a.out)
