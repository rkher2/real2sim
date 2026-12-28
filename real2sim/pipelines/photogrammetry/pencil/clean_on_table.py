"""Isolate an object resting on a table from a scanned mesh, and close its hidden underside on the
table plane. Original faces are never moved; faces are only removed, and new ones added at the bottom.
Usage: python3 clean_on_table.py MESH_IN ROI_JSON MESH_OUT [--cut-frac 0.1]
ROI_JSON holds table_normal, table_point (the table plane) and painted/diameter info from roi_masks.py."""
import sys, json, argparse
import numpy as np
import trimesh

p = argparse.ArgumentParser()
p.add_argument('mesh_in'); p.add_argument('roi'); p.add_argument('mesh_out')
p.add_argument('--cut-frac', type=float, default=0.10,
               help='remove everything lower than this fraction of the object height (table + fringe)')
p.add_argument('--max-side', type=float, default=0.75,
               help='drop faces farther than this many object widths from the centre line (0 = off)')
a = p.parse_args()
roi = json.load(open(a.roi))
n = np.array(roi['table_normal']); p0 = np.array(roi['table_point'])
D = 2 * roi['body_radius']

m = trimesh.load(a.mesh_in, force='mesh', process=True)
print(f'input: {len(m.vertices):,} vertices, {len(m.faces):,} faces')

# refine the plane locally: table points near the object (more accurate than the global fit)
h = (m.vertices - p0) @ n
near_table = np.abs(h) < 0.15 * D
if near_table.sum() > 100:
    q = m.vertices[near_table]
    c = q.mean(0); _, _, vt = np.linalg.svd(q - c, full_matrices=False)
    n2 = vt[2] * np.sign(vt[2] @ n)
    p0, n = c, n2
    h = (m.vertices - p0) @ n
top = np.percentile(h, 99.5)
cut = a.cut_frac * top
print(f'object height above table: {top:.4f} units; cutting below {cut:.4f}')

# 1. drop the table and everything hugging it, and anything farther from the object's centre line
#    than the object itself can reach (table remnants that survived the height cut)
keep = h[m.faces].mean(1) >= cut
if 'axis' in roi and a.max_side > 0:
    ax = np.array(roi['axis']); ax = ax - (ax @ n) * n; ax /= np.linalg.norm(ax)
    ca = (np.array(roi['a']) + np.array(roi['b'])) / 2
    fc = m.triangles_center - ca
    lateral = np.abs(fc @ np.cross(n, ax))
    # centre the band on the object: median lateral offset of high points
    hi_pts = h[m.faces].mean(1) > 0.5 * top
    off = np.median((fc @ np.cross(n, ax))[hi_pts])
    lateral = np.abs(fc @ np.cross(n, ax) - off)
    keep &= lateral < a.max_side * D
m = trimesh.Trimesh(m.vertices, m.faces[keep], process=False)
m.remove_unreferenced_vertices()

# 2. keep the largest connected piece (the object)
parts = m.split(only_watertight=False)
parts = sorted(parts, key=lambda x: x.area, reverse=True)
m = parts[0]
print(f'kept the largest piece: {len(m.faces):,} faces (dropped {len(parts) - 1} fragments, '
      f'{100 * sum(x.area for x in parts[1:]) / sum(x.area for x in parts):.1f}% of area)')

# 3. tidy the rim: drop spikes/dangling faces and faces on tangled edges until the rim is clean
for _ in range(30):
    e = np.sort(np.vstack([m.faces[:, [0, 1]], m.faces[:, [1, 2]], m.faces[:, [2, 0]]]), 1)
    _, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    per = cnt[inv.ravel()].reshape(3, -1).T
    bad = ((per == 1).sum(1) >= 2) | (per > 2).any(1)
    if not bad.any():
        break
    m = trimesh.Trimesh(m.vertices, m.faces[~bad], process=False)
    m.remove_unreferenced_vertices()
    m = sorted(m.split(only_watertight=False), key=lambda x: x.area, reverse=True)[0]

# 4. boundary loops
F = m.faces
d = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
_, inv, cnt = np.unique(np.sort(d, 1), axis=0, return_inverse=True, return_counts=True)
bd = d[cnt[inv.ravel()] == 1]
nxt = {}
for x, y in bd:
    nxt.setdefault(int(x), []).append(int(y))
used, loops = set(), []
for x0 in list(nxt):
    for y0 in nxt[x0]:
        if (x0, y0) in used:
            continue
        L, cur, ok = [x0], y0, True
        used.add((x0, y0))
        while cur != x0:
            cand = [y for y in nxt.get(cur, []) if (cur, y) not in used]
            if not cand:
                ok = False; break
            used.add((cur, cand[0])); L.append(cur); cur = cand[0]
        if ok and len(L) >= 3:
            loops.append(L)
loops.sort(key=len, reverse=True)
print(f'openings: {len(loops)}; sizes {[len(l) for l in loops[:5]]}')

V = list(m.vertices); newF = []
hv = (m.vertices - p0) @ n
for li, L in enumerate(loops):
    k = len(L)
    Lh = hv[L]
    is_bottom = Lh.mean() < 3 * cut                    # the opening left by removing the table
    if li == 0 and is_bottom:
        # skirt from the rim straight down to the table plane, then a flat cap on the plane
        down = [len(V) + j for j in range(k)]
        for j, vi in enumerate(L):
            V.append(m.vertices[vi] - hv[vi] * n)
        for j in range(k):
            a0, a1 = L[j], L[(j + 1) % k]
            b0, b1 = down[j], down[(j + 1) % k]
            newF += [[a1, a0, b0], [a1, b0, b1]]     # opposite winding to the existing rim edge
        ctr = len(V); V.append(np.mean([V[i] for i in down], 0))
        newF += [[down[(j + 1) % k], down[j], ctr] for j in range(k)]
        print(f'  bottom opening ({k} edge vertices): skirt down {Lh.mean():.4f} units to the table, flat cap')
    else:
        # small hole: flat constrained triangulation in its best-fit plane (no fan through the inside)
        B = m.vertices[L]; cB = B.mean(0)
        _, _, vt = np.linalg.svd(B - cB, full_matrices=False)
        X2 = (B - cB) @ vt[:2].T
        tri = None
        try:
            import triangle
            t = triangle.triangulate({'vertices': X2, 'segments': np.c_[np.arange(k), (np.arange(k) + 1) % k]}, 'p')
            if len(t['vertices']) == k:                          # no new points: a pure fill
                tri = t['triangles']
                f0 = next((r for r in tri if 0 in r and 1 in r), None)
                if f0 is None:
                    tri = None
                else:
                    r_ = list(f0); j0 = r_.index(0)
                    if r_[(j0 + 1) % 3] == 1:                   # same direction as the rim: flip
                        tri = tri[:, [0, 2, 1]]
        except Exception:
            tri = None
        if tri is not None:
            newF += [[L[x], L[y], L[z]] for x, y, z in tri]
        else:
            ctr = len(V); V.append(cB)
            newF += [[L[(j + 1) % k], L[j], ctr] for j in range(k)]
out = trimesh.Trimesh(np.array(V), np.vstack([m.faces, newF]), process=True)
trimesh.repair.fix_normals(out)
e = np.unique(np.sort(out.edges, 1), axis=0, return_counts=True)[1]
added = out.area_faces[len(m.faces):].sum() / out.area if len(newF) else 0
print(f'output: {len(out.faces):,} faces; watertight {out.is_watertight}; open edges {(e == 1).sum()}, '
      f'tangled edges {(e > 2).sum()}; new surface {100 * added:.1f}%')
out.export(a.mesh_out)
json.dump(dict(table_normal=n.tolist(), table_point=p0.tolist()), open(a.mesh_out + '.plane.json', 'w'))
