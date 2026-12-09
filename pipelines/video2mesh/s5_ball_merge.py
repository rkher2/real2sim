"""Stage 5 (round objects, two clips: top + flipped): clean, align, merge, check, scale, texture.

python s5_ball_merge.py OBJ_DIR --diameter-mm 73.8 [--mesh mesh_2048] [--cap-deg 40]
  OBJ_DIR has clip_a/ and clip_b/ (each: 2dgs/<mesh>/fuse_post.ply, data/sparse/0).
Writes OBJ_DIR/merge/: <obj>.obj + .mtl + texture.png (metres, z-up, resting on z=0), merged_raw.ply,
report.json (sphere fits, table check, registration, coverage, seam height vs noise), align_check.png.

Every clip's scan is in its own COLMAP frame (arbitrary scale), and the ball was turned over between clips,
so: each clip -> sphere fit (centre c, radius r) -> unit frame (x - c) / r with z = up from the table;
drop the cap around the table contact (seen badly or not at all); find the rotation of B onto A from the
seams and print (global search over SO(3), then colored ICP); Poisson-merge; scale to the spec diameter.
The sphere fit only aligns and scales: the surface kept is the scan's."""
import argparse, json, os, sys, time
import numpy as np, open3d as o3d, pycolmap, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

ap = argparse.ArgumentParser()
ap.add_argument("obj_dir"); ap.add_argument("--diameter-mm", type=float, required=True)
ap.add_argument("--mesh", default="mesh_2048"); ap.add_argument("--cap-deg", type=float, default=40.0)
ap.add_argument("--name", default=None); ap.add_argument("--n-rot", type=int, default=30000)
a = ap.parse_args()
W = a.obj_dir.rstrip("/"); name = a.name or os.path.basename(W); out = f"{W}/merge"; os.makedirs(out, exist_ok=True)
if os.path.exists(f"{out}/report.json"): (print("skip: merge/report.json exists"), sys.exit(0))
rep, t0 = {"name": name, "spec_diameter_mm": a.diameter_mm, "scale_source": "spec (regulation ball), unchecked"}, time.time()


def sphere_fit(P):
    A = np.c_[2 * P, np.ones(len(P))]; b = (P ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None); c = x[:3]; return c, float(np.sqrt(x[3] + c @ c))


def robust_sphere(P, it=4):
    keep = np.ones(len(P), bool)
    for _ in range(it):
        c, r = sphere_fit(P[keep]); d = np.abs(np.linalg.norm(P - c, axis=1) - r)
        keep = d < max(3 * np.median(d[keep]) * 1.4826, 1e-9)
    return c, r, keep


def up_from_table(clip):
    """Table plane from COLMAP's sparse points (the table dominates them); up = toward the cameras."""
    rec = pycolmap.Reconstruction(f"{clip}/data/sparse/0")
    X = np.array([p.xyz for p in rec.points3D.values()])
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X))
    ext = np.linalg.norm(X.max(0) - X.min(0))
    (A_, B_, C_, D_), inl = pc.segment_plane(ext * 0.005, 3, 3000)
    n = np.array([A_, B_, C_]); s = np.linalg.norm(n); n, d = n / s, D_ / s
    cams = np.array([im.projection_center() for im in rec.images.values()])
    if np.median(cams @ n + d) < 0: n, d = -n, -d
    return n, d, len(inl) / len(X)


def load_clip(tag):
    clip = f"{W}/clip_{tag}"
    m = o3d.io.read_triangle_mesh(f"{clip}/2dgs/{a.mesh}/fuse_post.ply")
    tri, cnt, _ = m.cluster_connected_triangles(); tri, cnt = np.asarray(tri), np.asarray(cnt)
    m.remove_triangles_by_mask(tri != np.argmax(cnt)); m.remove_unreferenced_vertices()
    V = np.asarray(m.vertices); Cv = np.asarray(m.vertex_colors)
    c, r, keep = robust_sphere(V)
    n, d, inl = up_from_table(clip)
    info = {"mesh_vertices": len(V), "sphere_inlier_frac": round(float(keep.mean()), 3),
            "table_inlier_frac_of_sparse": round(inl, 3),
            # a ball resting on the table: its centre sits one radius above the plane (independent of scale)
            "centre_height_over_radius": round(float((c @ n + d) / r), 3)}
    # unit frame, z = up
    z = n; x = np.cross(z, [1, 0, 0] if abs(z[0]) < 0.9 else [0, 1, 0]); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z]); U = (V - c) @ R.T / r
    m.vertices = o3d.utility.Vector3dVector(U); m.compute_vertex_normals()
    N = np.asarray(m.vertex_normals)
    # drop the cap around the table contact (direction within cap-deg of straight down)
    good = U[:, 2] / np.linalg.norm(U, axis=1) > -np.cos(np.radians(a.cap_deg))
    info["kept_after_cap"] = round(float(good.mean()), 3)
    rad = np.linalg.norm(U, axis=1)
    info["radial_resid_rms_unit"] = round(float(np.sqrt(np.mean((rad[good] - 1) ** 2))), 5)
    return dict(U=U[good], C=Cv[good], N=N[good], info=info, mesh=m)


A, B = load_clip("a"), load_clip("b")
rep["clip_a"], rep["clip_b"] = A["info"], B["info"]
print(json.dumps(rep, indent=1), flush=True)


def feat(Cv):
    """seam red and print/ink dark, from the scan's colour: two marker classes that break the ball's symmetry."""
    r, g, b = Cv.T; lum = Cv.mean(1)
    red = (r - np.maximum(g, b) > 0.12) & (r > 0.35)
    ink = (lum < 0.45) & ~red
    return red, ink


def subsample(P, k, seed=0):
    idx = np.random.default_rng(seed).choice(len(P), min(k, len(P)), replace=False); return idx


ra, ia = feat(A["C"]); rb, ib = feat(B["C"])
rep["marker_points"] = {"a_red": int(ra.sum()), "a_ink": int(ia.sum()), "b_red": int(rb.sum()), "b_ink": int(ib.sum())}
Ar = A["U"][ra][subsample(A["U"][ra], 3000)]; Ai = A["U"][ia][subsample(A["U"][ia], 1500, 1)]
Br = B["U"][rb][subsample(B["U"][rb], 3000, 2)]; Bi = B["U"][ib][subsample(B["U"][ib], 1500, 3)]
Ar /= np.linalg.norm(Ar, axis=1, keepdims=True); Ai /= np.linalg.norm(Ai, axis=1, keepdims=True)
Br /= np.linalg.norm(Br, axis=1, keepdims=True); Bi /= np.linalg.norm(Bi, axis=1, keepdims=True)
Aall = A["U"][subsample(A["U"], 20000, 4)]; Aall /= np.linalg.norm(Aall, axis=1, keepdims=True)
ta, tr_, ti = cKDTree(Aall), cKDTree(Ar), cKDTree(Ai)
TOL = 0.035  # ~1.3 mm on the real ball


def score(Rm):
    """Of B's markers that land where A has surface, the fraction that land on A's markers of the same kind."""
    s, n = 0.0, 0
    for P, tree in ((Br, tr_), (Bi, ti)):
        Q = P @ Rm.T
        seen = ta.query(Q, distance_upper_bound=0.03)[0] < np.inf
        if seen.sum() < 30: return 0.0, 0
        hit = tree.query(Q[seen], distance_upper_bound=TOL)[0] < np.inf
        s += hit.sum(); n += seen.sum()
    return s / max(n, 1), n


# global search over SO(3), then local refinement around the best few
Rs = Rot.random(a.n_rot, random_state=0)
sc = np.array([score(R.as_matrix())[0] for R in Rs])
top = np.argsort(sc)[::-1][:8]; cands = []
for k in top:
    best, bs = Rs[k], sc[k]
    for step in (0.08, 0.04, 0.02, 0.01):
        for _ in range(60):
            Rn = Rot.from_rotvec(np.random.default_rng().normal(0, step, 3)) * best
            s = score(Rn.as_matrix())[0]
            if s > bs: best, bs = Rn, s
    cands.append((bs, best))
cands.sort(key=lambda t: -t[0])
(bs, Rbest), second = cands[0], cands[1]
ang_gap = np.degrees((cands[1][1] * Rbest.inv()).magnitude())
rep["registration"] = {"marker_match_best": round(float(bs), 3), "runner_up": round(float(second[0]), 3),
                       "runner_up_angle_deg": round(float(ang_gap), 1), "search_rotations": a.n_rot}
# refine with colored ICP on the full clouds (rotation + small translation, unit frame)
def pcd(D, R=np.eye(3)):
    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(D["U"] @ R.T))
    p.colors = o3d.utility.Vector3dVector(D["C"]); p.normals = o3d.utility.Vector3dVector(D["N"] @ R.T); return p
pa, pb = pcd(A), pcd(B, Rbest.as_matrix())
T = np.eye(4)
for vox in (0.02, 0.01, 0.005):
    q = o3d.pipelines.registration.registration_colored_icp(
        pb.voxel_down_sample(vox), pa.voxel_down_sample(vox), vox * 2, T,
        o3d.pipelines.registration.TransformationEstimationForColoredICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=60))
    T = q.transformation
rep["registration"].update({"colored_icp_fitness": round(q.fitness, 3), "colored_icp_rmse_unit": round(q.inlier_rmse, 5),
                            "icp_extra_rot_deg": round(float(np.degrees(Rot.from_matrix(T[:3, :3]).magnitude())), 2),
                            "icp_shift_unit": round(float(np.linalg.norm(T[:3, 3])), 4)})
pb.transform(T)
print(json.dumps(rep["registration"], indent=1), flush=True)

# coverage of the sphere's directions by the merged data (1 deg-ish bins via a Fibonacci sphere)
merged = pa + pb
P = np.asarray(merged.points); dirs = P / np.linalg.norm(P, axis=1, keepdims=True)
k = 20000; i = np.arange(k) + 0.5; phi = np.arccos(1 - 2 * i / k); th = np.pi * (1 + 5 ** 0.5) * i
F = np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
covered = cKDTree(dirs).query(F, distance_upper_bound=0.03)[0] < np.inf
rep["coverage_frac_of_sphere"] = round(float(covered.mean()), 3)

# Poisson merge -> watertight; trim the low-density skin Poisson invents far from data
merged = merged.voxel_down_sample(0.002)
merged.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30))
merged.orient_normals_consistent_tangent_plane(30)
if np.mean(np.sum(np.asarray(merged.normals) * np.asarray(merged.points), 1)) < 0:
    merged.normals = o3d.utility.Vector3dVector(-np.asarray(merged.normals))
mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(merged, depth=10)
dens = np.asarray(dens)
mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.01))
tri, cnt, _ = mesh.cluster_connected_triangles(); tri, cnt = np.asarray(tri), np.asarray(cnt)
mesh.remove_triangles_by_mask(tri != np.argmax(cnt)); mesh.remove_unreferenced_vertices()
tm = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles), process=True)
trimesh.repair.fill_holes(tm); trimesh.repair.fix_normals(tm)
rep["merged"] = {"faces": int(len(tm.faces)), "watertight": bool(tm.is_watertight)}

# seam ridge vs noise, on the merged surface (unit frame -> mm with the spec radius)
mm = a.diameter_mm / 2
Vv = tm.vertices; rad = np.linalg.norm(Vv, axis=1)
Ccol = np.asarray(merged.colors)[cKDTree(np.asarray(merged.points)).query(Vv)[1]]
red, ink = feat(Ccol)
far_from_seam = cKDTree(Vv[red]).query(Vv)[0] > 0.06 if red.any() else np.ones(len(Vv), bool)
white = ~red & ~ink & far_from_seam
base = np.median(rad[white])
seam_h = (np.median(rad[red]) - base) * mm if red.any() else float("nan")
noise = 1.4826 * np.median(np.abs(rad[white] - base)) * mm
rep["seam_check"] = {"seam_height_mm": round(float(seam_h), 3), "white_leather_noise_mm": round(float(noise), 3),
                     "ratio": round(float(seam_h / noise), 2) if noise > 0 else None,
                     "note": "seam height = median radius on red stitching minus white leather >1.3 mm from it; "
                             "noise = robust spread of white leather radius (includes real out-of-roundness)"}
d_extent = (Vv.max(0) - Vv.min(0)) * mm
rep["extents_mm_unit_scaled"] = [round(float(v), 2) for v in d_extent]

# metres, z-up, resting on z = 0 (scale: the scan's own robust diameter set to the spec)
s = a.diameter_mm / 1000 / (2 * base)
tm.vertices = Vv * s; tm.vertices[:, 2] -= tm.vertices[:, 2].min()
cols = (np.clip(Ccol, 0, 1) * 255).astype(np.uint8)
raw = tm.copy(); raw.visual.vertex_colors = np.c_[cols, np.full(len(cols), 255, np.uint8)]
raw.export(f"{out}/merged_raw.ply")

# decimate to ~200k faces, UV-unwrap (xatlas), bake vertex colours into a 4096 texture
import fast_simplification, xatlas
from PIL import Image
v2, f2 = fast_simplification.simplify(tm.vertices, tm.faces, target_reduction=max(0.0, 1 - 200000 / len(tm.faces)))
vmap, f3, uv = xatlas.parametrize(v2, f2)
v3 = v2[vmap]
TEX = 4096
img = np.zeros((TEX, TEX, 3), np.uint8); fill = np.zeros((TEX, TEX), bool)
ctree = cKDTree(tm.vertices)
for f in f3:
    p = uv[f] * (TEX - 1); lo = np.floor(p.min(0)).astype(int); hi = np.ceil(p.max(0)).astype(int)
    xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1)); q = np.c_[xs.ravel(), ys.ravel()] + 0.5
    T2 = np.c_[p[1] - p[0], p[2] - p[0]]
    if abs(np.linalg.det(T2)) < 1e-12: continue
    w = np.linalg.solve(T2, (q - p[0]).T).T; b = np.c_[1 - w.sum(1), w]
    ins = (b > -0.02).all(1)
    if not ins.any(): continue
    X = b[ins] @ v3[f]; px = q[ins].astype(int)
    img[TEX - 1 - px[:, 1], px[:, 0]] = cols[ctree.query(X)[1]]; fill[TEX - 1 - px[:, 1], px[:, 0]] = True
# dilate the charts a few px so mip-mapping doesn't bleed black
import cv2
for _ in range(8):
    dil = cv2.dilate(img, np.ones((3, 3), np.uint8)); img[~fill] = dil[~fill]; fill = cv2.dilate(fill.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
Image.fromarray(img).save(f"{out}/{name}_texture.png")
with open(f"{out}/{name}.mtl", "w") as fh:
    fh.write(f"newmtl {name}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd {name}_texture.png\n")
with open(f"{out}/{name}.obj", "w") as fh:
    fh.write(f"mtllib {name}.mtl\nusemtl {name}\n")
    fh.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in v3)
    fh.writelines(f"vt {u:.6f} {v:.6f}\n" for u, v in uv)
    fh.writelines(f"f {i+1}/{i+1} {j+1}/{j+1} {k+1}/{k+1}\n" for i, j, k in f3)
rep["export"] = {"obj": f"{out}/{name}.obj", "faces": int(len(f3)), "texture_px": TEX,
                 "bbox_mm": [round(float(v) * 1000, 2) for v in (v3.max(0) - v3.min(0))]}

# alignment check picture: A's markers and B's (registered) markers, unrolled lon/lat
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(10, 5))
for D, mk, colr, lab in ((A, None, "tab:red", "clip A"), (B, None, "tab:blue", "clip B (registered)")):
    Q = (D["U"] @ (Rbest.as_matrix().T if lab != "clip A" else np.eye(3)))
    if lab != "clip A": Q = Q @ T[:3, :3].T + T[:3, 3]
    r_, i_ = feat(D["C"]); Q = Q[r_ | i_]; Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    ax.scatter(np.degrees(np.arctan2(Q[:, 1], Q[:, 0])), np.degrees(np.arcsin(Q[:, 2])), s=0.3, c=colr, label=lab, alpha=0.5)
ax.set_xlabel("longitude (deg)"); ax.set_ylabel("latitude (deg)"); ax.legend(markerscale=20)
ax.set_title("seam + print markers after registration (overlap should coincide)")
fig.savefig(f"{out}/align_check.png", dpi=110, bbox_inches="tight")
rep["time_s"] = round(time.time() - t0)
json.dump(rep, open(f"{out}/report.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k not in ("clip_a", "clip_b")}, indent=1))
