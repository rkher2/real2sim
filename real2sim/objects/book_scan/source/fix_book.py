"""Repair the book scan: remove the table patch and base fringe, close the bottom flat, seal gaps.
Original triangles, positions and UVs are never modified; faces are only removed or added."""
import numpy as np
import trimesh
import triangle
from PIL import Image

B = '/tmp/claude-0/-home-claude/14dcba19-e128-5e61-a7a0-3932b8c72a7c/scratchpad/bookscan'
d = np.load(f'{B}/raw.npz')
P, F, UV = d['P'].astype(float), d['F'], d['UV'].astype(float)
pl = np.load(f'{B}/plane.npy'); n_up, p0 = pl[:3], pl[3:]

_, canon = np.unique(np.round(P, 7), axis=0, return_inverse=True)
canon = canon.ravel()
CF = canon[F]
rep = np.zeros(canon.max() + 1, int); rep[canon] = np.arange(len(P))


def edge_info(mask):
    f = CF[mask]
    directed = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(directed, 1), axis=0, return_inverse=True, return_counts=True)
    return f, directed, inv.ravel(), cnt


# 1. remove the table patch and base fringe (everything within 1.5 mm of the table)
cen = P[F].mean(1)
keep = ((cen - p0) @ n_up) >= 0.0015
removed_table = (~keep).sum()

# 2. keep the main piece and tidy the rim (spikes, tangles), as for the football
for it in range(40):
    idx = np.where(keep)[0]
    f, directed, inv, cnt = edge_info(keep)
    per_face = inv.reshape(3, -1).T
    nb = (cnt[per_face] == 1).sum(1)
    nonman = (cnt[per_face] > 2).any(1)
    be = np.sort(directed[cnt[inv] == 1], 1)
    vb, vc = np.unique(be.ravel(), return_counts=True)
    bow = set(vb[vc > 2].tolist())
    bowf = np.array([any(x in bow for x in r) for r in f]) if bow else np.zeros(len(f), bool)
    drop = (nb >= 2) | nonman | bowf
    m = trimesh.Trimesh(np.zeros((canon.max() + 1, 3)), CF[keep], process=False)
    lab = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
    drop |= lab != np.bincount(lab).argmax()
    if not drop.any():
        break
    keep[idx[drop]] = False
print(f'removed {removed_table} table/fringe faces; rim tidied in {it} passes; kept {keep.sum()} of {len(F)}')

# 3. boundary loops (split at pinch points into simple loops)
def loops_of(mask):
    f, directed, inv, cnt = edge_info(mask)
    bd = directed[cnt[inv] == 1]
    nxt = {}
    for a, b in bd:
        nxt.setdefault(int(a), []).append(int(b))
    used, out = set(), []
    for a0 in list(nxt):
        for b0 in list(nxt[a0]):
            if (a0, b0) in used:
                continue
            loop, cur, ok = [a0], b0, True
            used.add((a0, b0))
            while cur != a0:
                cand = [y for y in nxt.get(cur, []) if (cur, y) not in used]
                if not cand:
                    ok = False; break
                used.add((cur, cand[0])); loop.append(cur); cur = cand[0]
            if ok:
                stack, pos = [], {}
                for v in loop:                         # split at repeated vertices
                    if v in pos:
                        i = pos[v]; sub = stack[i:]
                        if len(sub) >= 3: out.append(sub)
                        for x in sub[1:]: pos.pop(x, None)
                        stack = stack[:i + 1]
                    else:
                        pos[v] = len(stack); stack.append(v)
                if len(stack) >= 3: out.append(stack)
    return out


def crossings(X):
    def o(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    k, out = len(X), []
    for i in range(k):
        for j in range(i + 2, k):
            if i == 0 and j == k - 1:
                continue
            a, b, c, d = X[i], X[(i + 1) % k], X[j], X[(j + 1) % k]
            if o(a, b, c) != o(a, b, d) and o(c, d, a) != o(c, d, b):
                out.append((i, j))
    return out


def flat2d(Bv):
    c = Bv.mean(0); _, _, vt = np.linalg.svd(Bv - c)
    return (Bv - c) @ vt[:2].T, c, vt


# untangle: trim the faces forming any spur where a hole's outline crosses itself
for it in range(20):
    loops = sorted(loops_of(keep), key=len, reverse=True)
    bad = []
    for loop in loops:
        if len(loop) <= 12:
            continue
        X2, _, _ = flat2d(P[rep[np.array(loop)]])
        for i, j in crossings(X2):
            spur = loop[i + 1:j + 1] if (j - i) <= len(loop) / 2 else loop[j + 1:] + loop[:i + 1]
            bad += spur
    if not bad:
        break
    bad = set(bad)
    idx = np.where(keep)[0]
    keep[idx[np.array([any(v in bad for v in r) for r in CF[idx]])]] = False
print(f'untangled the outlines in {it} passes')
med_edge = np.median(np.linalg.norm(P[F[:, 0]] - P[F[:, 1]], axis=1))
max_area = (2.5 * med_edge) ** 2 / 2
print(f'holes: {len(loops)}; sizes {[len(l) for l in loops[:6]]}')

# 4. fill: the big bottom opening flat (constrained triangulation in its best-fit plane), others as fans
newP, newF, base = [], [], 0
for li, loop in enumerate(loops):
    Bv = P[rep[np.array(loop)]]; k = len(loop)
    X2, c, vt = flat2d(Bv)
    T = None
    if k > 12:
        area = 0.5 * abs(np.dot(X2[:, 0], np.roll(X2[:, 1], -1)) - np.dot(X2[:, 1], np.roll(X2[:, 0], -1)))
        try:
            t = triangle.triangulate({'vertices': X2, 'segments': np.c_[np.arange(k), (np.arange(k) + 1) % k]},
                                     f'pqYa{max_area:.12f}')
            if len(t['vertices']) >= k and np.allclose(t['vertices'][:k], X2):
                inner = t['vertices'][k:]
                Vp = np.vstack([Bv, c + inner @ vt[:2]]) if len(inner) else Bv
                T = t['triangles']
                tri = next((r for r in T if 0 in r and 1 in r), None)
                if tri is None:
                    T = None
                else:
                    r = list(tri); j = r.index(0)
                    if r[(j + 1) % 3] == 1:               # same direction as the mesh -> flip
                        T = T[:, [0, 2, 1]]
        except Exception:
            T = None
    if T is None:                                       # fan from the centre
        Vp = np.vstack([Bv, c])
        T = np.array([[(j + 1) % k, j, k] for j in range(k)])
    newP.append(Vp); newF.append(T + base); base += len(Vp)
    if li < 3:
        print(f'  hole {li}: {k} edge vertices -> {len(T)} new faces ({"flat triangulation" if len(Vp) > k + 1 or k > 12 else "fan"})')
NP, NF = np.vstack(newP), np.vstack(newF)

# 5. texture for the new faces: a plain patch of the page-edge colour (the bottom is page edges)
tex = np.asarray(Image.open(f'{B}/diffuse.jpg').convert('RGB')).astype(float); H = tex.shape[0]
up_faces = keep & ((P[F].mean(1) - p0) @ n_up > np.ptp((P - p0) @ n_up) * 0.97) & \
    (np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ n_up > 0)
fuv = UV[F[up_faces]].mean(1)
samp = tex[np.clip(((1 - fuv[:, 1]) * H).astype(int), 0, H - 1), np.clip((fuv[:, 0] * H).astype(int), 0, H - 1)]
target = np.median(samp, 0)
best = None; S = 128
for y in range(0, H - S, 64):
    for x in range(0, H - S, 64):
        blk = tex[y:y + S, x:x + S].reshape(-1, 3)
        sc = np.linalg.norm(blk.mean(0) - target) + 2 * blk.std(0).mean()
        if best is None or sc < best[0]:
            best = (sc, x, y)
_, x0, y0 = best
patch_uv = np.array([(x0 + S / 2) / H, 1 - (y0 + S / 2) / H])
print(f'top-edge (pages) colour {target.round()}; patch texture from a plain window at px ({x0},{y0})')

# 6. assemble, verify, save
allP = np.vstack([P, NP]); allUV = np.vstack([UV, np.repeat(patch_uv[None], len(NP), 0)])
allF = np.vstack([F[keep], NF + len(P)])
used = np.unique(allF); remap = -np.ones(len(allP), int); remap[used] = np.arange(len(used))
oP, oUV, oF = allP[used], allUV[used], remap[allF]
is_patch = np.r_[np.zeros(keep.sum(), bool), np.ones(len(NF), bool)]
g = trimesh.Trimesh(oP, oF, process=False); g.merge_vertices(merge_tex=True, merge_norm=True)
cnt = np.unique(np.sort(g.edges, 1), axis=0, return_counts=True)[1]
print(f'result: {len(oF)} faces ({keep.sum()} original, {len(NF)} new = {100 * g.area_faces[is_patch].sum() / g.area:.1f}% of surface)')
print(f'watertight {g.is_watertight}, consistent winding {g.is_winding_consistent}, open {(cnt == 1).sum()}, '
      f'non-manifold {(cnt > 2).sum()}')
orig = used[used < len(P)]
print(f'original vertices kept {len(orig)}: positions changed {int((oP[:len(orig)] != P[orig]).any(1).sum())}, '
      f'UVs changed {int((oUV[:len(orig)] != UV[orig]).any(1).sum())}')
np.savez(f'{B}/fixed.npz', P=oP, F=oF, UV=oUV, is_patch=is_patch)
