#!/usr/bin/env python3
"""
make_variants.py - build cost/fidelity variants of a scanned object for simulator benchmarking.

Separates the two things a scanned object changes:
  COLLISION (physics cost):  box   = oriented box primitive fitted to the scan
                             hull  = one convex hull of the scan (capped at 64 verts, PhysX's limit)
                             decomp= the object's convex decomposition (its *_colN.obj pieces)
  VISUAL (render cost):      box_plain   = the box, flat colour
                             box_scantex = the box with the scan's colours baked onto it (prism + scan texture)
                             scan_<F>k_t<T> = scan mesh decimated to F thousand faces (quadric collapse), then
                                              xatlas UV unwrap + scan colours baked at T px; 'full' = untouched
                             scan_<F>k_plain = decimated, no texture

Input: an object folder made by scan_to_sim.py (MuJoCo <name>.xml + meshes/).
Output: OUT/ with meshes, textures and manifest.json (sizes, face counts, file bytes for every variant).

    python3 make_variants.py objects/book_scan --out variants/book_scan
    python3 make_variants.py objects/book_scan --out variants/book_scan --faces 50 20 5 1 --tex 4096 1024 256

Needs: numpy trimesh scipy pillow opencv-python pymeshlab xatlas  (pymeshlab needs libOpenGL: apt install libopengl0)
"""
import argparse, json, os, shutil, xml.etree.ElementTree as ET
import numpy as np, trimesh
from PIL import Image
from scipy.spatial import cKDTree
Image.MAX_IMAGE_PIXELS = None


def parse(obj_dir, name):
    root = ET.parse(os.path.join(obj_dir, f'{name}.xml')).getroot()
    meshes = {m.get('name'): m.get('file') for m in root.iter('mesh')}
    tex = {t.get('name'): t.get('file') for t in root.iter('texture')}
    mats = {m.get('name'): m.get('texture') for m in root.iter('material')}
    body = next(b for b in root.iter('body') if b.get('name') == name)
    vis, texf, cols = None, None, []
    for g in body.findall('geom'):
        if g.get('contype') == '0' and g.get('conaffinity') == '0':
            if g.get('type') == 'mesh':
                vis = os.path.join(obj_dir, meshes[g.get('mesh')])
                if g.get('material') and mats.get(g.get('material')):
                    texf = os.path.join(obj_dir, tex[mats[g.get('material')]])
        elif g.get('type') == 'mesh':
            cols.append(os.path.join(obj_dir, meshes[g.get('mesh')]))
    return vis, texf, cols


def decimate(vis_obj, faces, out_obj):
    """Quadric decimation of the geometry only (texture is re-baked afterwards)."""
    import pymeshlab
    ms = pymeshlab.MeshSet(); ms.load_new_mesh(vis_obj)
    ms.meshing_remove_duplicate_vertices()
    if ms.current_mesh().face_number() > faces:
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(faces), preserveboundary=True, preservenormal=True,
                                                    planarquadric=True, qualitythr=0.3)
    m = ms.current_mesh()
    return trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), process=False)


class ScanColors:
    """Nearest-surface colour lookup on the textured scan (for baking textures onto other meshes)."""
    def __init__(self, scan, img, n=2_000_000):
        pts, fid = trimesh.sample.sample_surface(scan, n, seed=0)
        bary = trimesh.triangles.points_to_barycentric(scan.triangles[fid], pts)
        uv = np.einsum('ij,ijk->ik', bary, scan.visual.uv[scan.faces[fid]])
        W, H = img.size; arr = np.asarray(img.convert('RGB'))
        px = np.clip((uv[:, 0] % 1 * (W - 1)).astype(int), 0, W - 1); py = np.clip(((1 - uv[:, 1] % 1) * (H - 1)).astype(int), 0, H - 1)
        self.col = arr[py, px]; self.tree = cKDTree(pts)
    def __call__(self, P, k=4):
        _, idx = self.tree.query(P, k=k); return self.col[idx].mean(1).astype(np.uint8)


def unwrap_and_bake(mesh, colors, size):
    """xatlas UV unwrap + bake scan colours into a size x size texture. Returns (V, VT, F, image)."""
    import xatlas, cv2
    vmap, F, VT = xatlas.parametrize(mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32))
    V = mesh.vertices[vmap]
    img = np.zeros((size, size, 3), np.uint8); fid = np.full((size, size), -1, np.int32)
    P = np.c_[VT[:, 0] * size, (1 - VT[:, 1]) * size]
    for i, tri in enumerate(np.round(P[F] * 4).astype(np.int32)):
        cv2.fillConvexPoly(fid, tri, i, lineType=cv2.LINE_8, shift=2)
    ys, xs = np.nonzero(fid >= 0); f = fid[ys, xs]
    A, B, C = P[F[f, 0]], P[F[f, 1]], P[F[f, 2]]
    q = np.c_[xs + 0.5, ys + 0.5]
    v0, v1, v2 = B - A, C - A, q - A
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1); d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 ** 2; den[den == 0] = 1e-12
    b1 = (d11 * d20 - d01 * d21) / den; b2 = (d00 * d21 - d01 * d20) / den; b0 = 1 - b1 - b2
    X = b0[:, None] * V[F[f, 0]] + b1[:, None] * V[F[f, 1]] + b2[:, None] * V[F[f, 2]]
    img[ys, xs] = colors(X)
    # pad charts so mip-mapping does not bleed black
    known = fid >= 0
    idx = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)[1]
    ky, kx = np.nonzero(known); lut = np.zeros((idx.max() + 1, 2), int); lut[idx[ky, kx]] = np.c_[ky, kx]
    nn = lut[idx]; img = img[nn[..., 0], nn[..., 1]]
    return V, VT, F, Image.fromarray(img)


def write_mtl(obj_path, tex_name):
    mtl = os.path.splitext(obj_path)[0] + '.mtl'
    lines = open(obj_path).read().splitlines()
    lines = [l for l in lines if not l.startswith(('mtllib', 'usemtl'))]
    hdr = [f'mtllib {os.path.basename(mtl)}', 'usemtl mat'] if tex_name else []
    open(obj_path, 'w').write('\n'.join(hdr + lines) + '\n')
    if tex_name:
        open(mtl, 'w').write(f'newmtl mat\nKd 1 1 1\nmap_Kd {tex_name}\n')


def bake_box_texture(scan, img, box_extents, box_T, size):
    """Colour a 6-face box atlas (3x2 grid) from the nearest point on the textured scan."""
    pts, fid = trimesh.sample.sample_surface(scan, 1_500_000)
    bary = trimesh.triangles.points_to_barycentric(scan.triangles[fid], pts)
    uv = np.einsum('ij,ijk->ik', bary, scan.visual.uv[scan.faces[fid]])
    W, H = img.size; arr = np.asarray(img.convert('RGB'))
    px = np.clip((uv[:, 0] * (W - 1)).astype(int), 0, W - 1); py = np.clip(((1 - uv[:, 1]) * (H - 1)).astype(int), 0, H - 1)
    col = arr[py, px]
    tree = cKDTree(pts)
    e = np.asarray(box_extents) / 2
    cell = size // 3; atlas = np.zeros((cell * 2, cell * 3, 3), np.uint8)
    # faces: +x -x +y -y +z -z ; each maps (u,v) in [-1,1]^2 to a point on that face (box frame)
    faces = [(0, 1, 2, 1), (0, -1, 2, 1), (1, 1, 0, 2), (1, -1, 0, 2), (2, 1, 0, 1), (2, -1, 0, 1)]
    g = (np.arange(cell) + 0.5) / cell * 2 - 1
    U, V = np.meshgrid(g, -g)
    uvs = {}
    for k, (axis, sgn, ua, va) in enumerate(faces):
        P = np.zeros((cell * cell, 3)); P[:, axis] = sgn * e[axis]; P[:, ua] = U.ravel() * e[ua]; P[:, va] = V.ravel() * e[va]
        Pw = trimesh.transform_points(P, box_T)
        _, idx = tree.query(Pw, k=4)
        c = col[idx].mean(1)
        r, cc = divmod(k, 3)
        atlas[r * cell:(r + 1) * cell, cc * cell:(cc + 1) * cell] = c.reshape(cell, cell, 3)
        uvs[k] = (cc, r)
    return Image.fromarray(atlas), uvs, faces


def box_mesh_with_atlas(extents, T, uvs, faces, cell_frac=(1 / 3, 1 / 2)):
    e = np.asarray(extents) / 2; V, VT, F = [], [], []
    for k, (axis, sgn, ua, va) in enumerate(faces):
        cc, r = uvs[k]
        for (u, v) in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            p = np.zeros(3); p[axis] = sgn * e[axis]; p[ua] = u * e[ua]; p[va] = v * e[va]
            V.append(p)
            VT.append(((cc + (u + 1) / 2) / 3, 1 - (r + (1 - (v + 1) / 2)) / 2))
        b = 4 * k
        tri = [(b, b + 1, b + 2), (b, b + 2, b + 3)]
        n = np.zeros(3); n[axis] = sgn
        a0 = V[b + 1] - V[b]; a1 = V[b + 2] - V[b]
        if np.dot(np.cross(a0, a1), n) < 0: tri = [(b, b + 2, b + 1), (b, b + 3, b + 2)]
        F += tri
    V = trimesh.transform_points(np.array(V), T)
    return V, np.array(VT), np.array(F)


def write_obj(path, V, F, VT=None, tex=None):
    with open(path, 'w') as f:
        if tex: f.write(f'mtllib {os.path.basename(path)[:-4]}.mtl\nusemtl mat\n')
        f.write(''.join(f'v {a:.7f} {b:.7f} {c:.7f}\n' for a, b, c in V))
        if VT is not None:
            f.write(''.join(f'vt {a:.6f} {b:.6f}\n' for a, b in VT))
            f.write(''.join(f'f {i+1}/{i+1} {j+1}/{j+1} {k+1}/{k+1}\n' for i, j, k in F))
        else:
            f.write(''.join(f'f {i+1} {j+1} {k+1}\n' for i, j, k in F))
    if tex: open(path[:-4] + '.mtl', 'w').write(f'newmtl mat\nKd 1 1 1\nmap_Kd {tex}\n')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('object_dir'); ap.add_argument('--name'); ap.add_argument('--out', required=True)
    ap.add_argument('--faces', type=float, nargs='+', default=[20, 5, 1], help='visual LODs, thousands of faces')
    ap.add_argument('--tex', type=int, nargs='+', default=[4096, 1024, 256], help='texture sizes (px)')
    ap.add_argument('--box-tex', type=int, default=1024)
    a = ap.parse_args()
    name = a.name or os.path.basename(os.path.normpath(a.object_dir))
    vis, texf, cols = parse(a.object_dir, name)
    os.makedirs(a.out, exist_ok=True); M = dict(object=name, source=os.path.abspath(a.object_dir), collision={}, visual={})
    scan = trimesh.load(vis, process=False)
    img = Image.open(texf) if texf else None
    print(f'{name}: visual {len(scan.faces)} faces, texture {img.size if img else None}, {len(cols)} collision pieces')

    # ---------------- collision variants
    hull_all = trimesh.util.concatenate([trimesh.load(c) for c in cols]).convex_hull if cols else scan.convex_hull
    obb = hull_all.bounding_box_oriented
    box_T, box_ext = obb.primitive.transform, obb.primitive.extents
    M['collision']['box'] = dict(type='box', extents=box_ext.tolist(), transform=box_T.tolist())
    h = hull_all
    if len(h.vertices) > 64:                       # PhysX cooks at most 64 hull vertices; do it ourselves, reproducibly
        h = trimesh.Trimesh(*_cap_hull(h, 64))
    write_obj(os.path.join(a.out, 'col_hull.obj'), h.vertices, h.faces)
    M['collision']['hull'] = dict(type='mesh', files=['col_hull.obj'], vertices=int(len(h.vertices)))
    dfiles = []
    for i, c in enumerate(cols):
        dst = f'col_decomp{i}.obj'; shutil.copy(c, os.path.join(a.out, dst)); dfiles.append(dst)
    M['collision']['decomp'] = dict(type='mesh', files=dfiles,
                                    vertices=int(sum(len(trimesh.load(os.path.join(a.out, f)).vertices) for f in dfiles)))

    # ---------------- visual variants
    V, VT, F = box_mesh_with_atlas(box_ext, box_T, {k: divmod(k, 3)[::-1] for k in range(6)},
                                   [(0, 1, 2, 1), (0, -1, 2, 1), (1, 1, 0, 2), (1, -1, 0, 2), (2, 1, 0, 1), (2, -1, 0, 1)])
    write_obj(os.path.join(a.out, 'vis_box_plain.obj'), V, F)
    M['visual']['box_plain'] = dict(file='vis_box_plain.obj', faces=12, texture=None)
    if img is not None:
        atlas, uvs, faces = bake_box_texture(scan, img, box_ext, box_T, a.box_tex)
        atlas.save(os.path.join(a.out, 'tex_box_scan.png'))
        V, VT, F = box_mesh_with_atlas(box_ext, box_T, uvs, faces)
        write_obj(os.path.join(a.out, 'vis_box_scantex.obj'), V, F, VT, 'tex_box_scan.png')
        M['visual']['box_scantex'] = dict(file='vis_box_scantex.obj', faces=12, texture='tex_box_scan.png', tex_px=atlas.size[0])
    # full scan
    shutil.copy(vis, os.path.join(a.out, 'vis_scan_full.obj'))
    if img is not None:
        ext = os.path.splitext(texf)[1]; shutil.copy(texf, os.path.join(a.out, 'tex_full' + ext))
        write_mtl(os.path.join(a.out, 'vis_scan_full.obj'), 'tex_full' + ext)
    M['visual']['scan_full'] = dict(file='vis_scan_full.obj', faces=int(len(scan.faces)),
                                    texture=('tex_full' + os.path.splitext(texf)[1]) if img else None, tex_px=img.size[0] if img else 0)
    colors = ScanColors(scan, img) if img is not None else None
    for fk in a.faces:
        tag = f'{fk:g}k'
        low = decimate(vis, fk * 1000, os.path.join(a.out, 'tmp.obj'))
        n = len(low.faces)
        write_obj(os.path.join(a.out, f'vis_scan_{tag}_plain.obj'), low.vertices, low.faces)
        M['visual'][f'scan_{tag}_plain'] = dict(file=f'vis_scan_{tag}_plain.obj', faces=int(n), texture=None)
        if colors is not None:
            V, VT, F, big = unwrap_and_bake(low, colors, max(a.tex))
            for T in a.tex:
                fn = f'tex_scan_{tag}_{T}.png'
                (big if T == big.size[0] else big.resize((T, T), Image.LANCZOS)).save(os.path.join(a.out, fn), optimize=True)
                write_obj(os.path.join(a.out, f'vis_scan_{tag}_t{T}.obj'), V, F, VT, fn)
                M['visual'][f'scan_{tag}_t{T}'] = dict(file=f'vis_scan_{tag}_t{T}.obj', faces=int(n), texture=fn, tex_px=T)
        print(f'  LOD {tag}: {n} faces')
    if os.path.exists(os.path.join(a.out, 'tmp.obj')): os.remove(os.path.join(a.out, 'tmp.obj'))
    for k, v in M['visual'].items():
        v['bytes'] = os.path.getsize(os.path.join(a.out, v['file'])) + (os.path.getsize(os.path.join(a.out, v['texture'])) if v.get('texture') else 0)
    json.dump(M, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print(f"wrote {len(M['visual'])} visual and {len(M['collision'])} collision variants to {a.out}")


def _cap_hull(h, n):
    """Greedy vertex reduction of a convex hull: keep the n vertices that best preserve its volume."""
    from scipy.spatial import ConvexHull
    P = h.vertices.copy()
    while len(P) > n:
        hv = ConvexHull(P).volume; best = None
        cand = np.random.default_rng(0).choice(len(P), min(len(P), 40), replace=False)
        for i in cand:
            v = ConvexHull(np.delete(P, i, 0)).volume
            if best is None or v > best[0]: best = (v, i)
        P = np.delete(P, best[1], 0)
    c = trimesh.Trimesh(P).convex_hull
    return c.vertices, c.faces


if __name__ == '__main__':
    main()
