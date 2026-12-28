#!/usr/bin/env python3
"""
scan_to_sim.py - turn a raw RealityScan export into sim-ready MuJoCo and URDF files.

Usage:
    python3 scan_to_sim.py book.obj --mass-g 450 --longest-cm 23.5

What it does, in order:
  1. Loads the mesh (.obj from iPhone, or .glb from Android).
  2. Keeps only the largest connected piece (drops floating scan fragments).
  3. Closes holes so the scan is a solid (needed for correct collision and mass properties).
  4. Orients the object in its most likely resting pose on a table (pick another with --pose),
     footprint squared up, longest footprint side along X, Z up.
  5. Scales it so the longest side matches your ruler measurement, in meters, and centers it.
  6. Decimates a copy to a target face count (default 30,000) for rendering.
  7. Splits it into convex pieces with CoACD (the collision geometry).
  8. Computes mass properties from your measured weight (uniform density assumed).
  9. Writes:  <name>.xml (MuJoCo object), scene.xml (object + floor, ready to view),
              <name>.urdf (for Isaac Sim's URDF importer), and the mesh files.
 10. Runs a quick MuJoCo drop test and reports whether the object settles.

Install once:
    pip3 install trimesh fast-simplification coacd mujoco scipy networkx

View the result:
    python3 -m mujoco.viewer --mjcf=<output folder>/scene.xml
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh


# ----------------------------------------------------------------------------- helpers

def log(msg):
    print(f"[scan_to_sim] {msg}")


def warn(msg):
    print(f"[scan_to_sim] WARNING: {msg}")


def load_mesh(path):
    loaded = trimesh.load(path, force="mesh", process=True)
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        sys.exit(f"Could not read a mesh from {path}")
    # Textured scans are cut into patches along texture seams (duplicate vertices with
    # different texture coordinates). Rebuild from geometry alone so the surface is one piece.
    mesh = trimesh.Trimesh(loaded.vertices, loaded.faces, process=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def keep_largest_piece(mesh):
    pieces = mesh.split(only_watertight=False)
    if len(pieces) <= 1:
        return mesh
    pieces = sorted(pieces, key=lambda m: m.area, reverse=True)
    kept = pieces[0]
    dropped_area = sum(p.area for p in pieces[1:]) / mesh.area
    log(f"Found {len(pieces)} separate pieces; kept the largest, dropped "
        f"{len(pieces) - 1} ({dropped_area:.1%} of surface area).")
    if dropped_area > 0.15:
        warn("The dropped pieces are a large share of the scan. Part of your object may be "
             "disconnected (for example, a second side that didn't merge). Check the result "
             "in the viewer.")
    return kept


def decimate(mesh, target_faces):
    if len(mesh.faces) <= target_faces:
        log(f"Mesh has {len(mesh.faces):,} faces; no decimation needed.")
        return mesh
    before = len(mesh.faces)
    try:
        mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
    except Exception as e:  # missing fast-simplification, etc.
        warn(f"Decimation failed ({e}); continuing with the full mesh.")
        return mesh
    log(f"Decimated {before:,} -> {len(mesh.faces):,} faces.")
    return mesh


def align_footprint(mesh):
    """Rotate about the vertical so the footprint lines up the way you'd lay a ruler on it,
    longer footprint side along X, and center the mesh at the origin.

    Uses the footprint's principal direction (follows symmetry: a mug's handle axis, a book's
    edges). For near-square footprints that direction is arbitrary, so it falls back to the
    smallest enclosing rectangle.
    """
    hull_xy = mesh.convex_hull.vertices[:, :2]

    def rect_area(angle):
        c, s = np.cos(-angle), np.sin(-angle)
        pts = hull_xy @ np.array([[c, -s], [s, c]]).T
        return np.prod(pts.max(axis=0) - pts.min(axis=0))

    pts = mesh.sample(20000)[:, :2]
    evals, evecs = np.linalg.eigh(np.cov((pts - pts.mean(axis=0)).T))
    pca_angle = np.arctan2(evecs[1, 1], evecs[0, 1])          # major principal direction

    T2, _ = trimesh.bounds.oriented_bounds_2D(hull_xy)
    min_angle = -np.arctan2(T2[1, 0], T2[0, 0])                # angle of the tightest rectangle

    diff = abs((pca_angle - min_angle + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    if diff < np.radians(10) or rect_area(pca_angle) > 1.1 * rect_area(min_angle):
        angle = min_angle      # straight-edged objects snap to their edges; square ones too
    else:
        angle = pca_angle      # symmetric shapes (a mug with a handle) follow their symmetry
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-angle, [0, 0, 1]))
    if mesh.extents[0] < mesh.extents[1]:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1]))
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    return mesh


def orient_and_scale(mesh, longest_m, pose_index):
    """Put the object in one of its stable resting poses, square up its footprint, scale it."""
    candidates = []
    if mesh.is_watertight and mesh.volume > 0:
        transforms, probs = trimesh.poses.compute_stable_poses(mesh)
        for T, prob in list(zip(transforms, probs))[:5]:
            m = mesh.copy()
            m.apply_transform(T)
            candidates.append((align_footprint(m), prob))
    if not candidates:   # not a closed solid: fall back to lying on its largest face
        m = mesh.copy()
        to_origin, extents = trimesh.bounds.oriented_bounds(m)
        m.apply_transform(to_origin)
        longest, middle, shortest = np.argsort(extents)[::-1]
        perm = np.eye(4)[[longest, middle, shortest, 3]]
        if np.linalg.det(perm[:3, :3]) < 0:
            perm[2, :3] *= -1
        m.apply_transform(perm)
        candidates.append((align_footprint(m), 1.0))
        log("Orientation: lying on its largest face (couldn't compute resting poses).")
    else:
        log("Resting poses on a table (most likely first):")
        for i, (m, prob) in enumerate(candidates):
            dims = m.extents * longest_m / m.extents.max() * 100
            tag = "  <- using this one" if i == min(pose_index, len(candidates) - 1) else ""
            log(f"  pose {i}: {prob:4.0%} likely, {dims[0]:.1f} x {dims[1]:.1f} cm footprint, "
                f"{dims[2]:.1f} cm tall{tag}")
        if pose_index >= len(candidates):
            warn(f"Only {len(candidates)} poses found; using pose {len(candidates) - 1}.")

    mesh = candidates[min(pose_index, len(candidates) - 1)][0]
    raw_extents = mesh.extents.copy()
    scale = longest_m / raw_extents.max()
    mesh.apply_scale(scale)
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    log(f"Raw scan size (arbitrary units): {np.round(raw_extents, 4)}; scale factor {scale:.5g}.")
    return mesh


def close_holes(mesh):
    """Close every hole by fanning triangles from each boundary loop to its center point.

    Scans usually have holes (most often the underside). Without closing them, the mesh is a
    hollow shell and both the collision pieces and the mass properties come out wrong.
    """
    trimesh.repair.fill_holes(mesh)  # cheap pass for tiny holes
    if mesh.is_watertight:
        return mesh, 0

    faces = mesh.faces
    directed = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    undirected = np.sort(directed, axis=1)
    _, inverse, counts = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
    boundary = directed[counts[inverse.ravel()] == 1]

    nxt = {}
    for a, b in boundary:
        if a in nxt:            # vertex touching the boundary twice: too tangled to fill here
            nxt[a] = None
        else:
            nxt[a] = b

    verts = list(mesh.vertices)
    new_faces = []
    seen = set()
    n_closed = 0
    for start in list(nxt):
        if start in seen or nxt.get(start) is None:
            continue
        loop, v = [], start
        while v is not None and v not in seen:
            seen.add(v)
            loop.append(v)
            v = nxt.get(v)
        if v != start or len(loop) < 3:
            continue
        center = len(verts)
        verts.append(mesh.vertices[loop].mean(axis=0))
        for i in range(len(loop)):
            a, b = loop[i], loop[(i + 1) % len(loop)]
            new_faces.append([b, a, center])   # reversed winding matches the existing surface
        n_closed += 1

    if new_faces:
        mesh = trimesh.Trimesh(np.array(verts), np.vstack([faces, new_faces]), process=True)
        trimesh.repair.fix_normals(mesh)
    return mesh, n_closed


def convex_decomposition(mesh, threshold, max_parts, remesh):
    import coacd
    coacd.set_log_level("error")
    cmesh = coacd.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces))
    result = coacd.run_coacd(cmesh, threshold=threshold, max_convex_hull=max_parts,
                             preprocess_mode="on" if remesh else "auto")
    parts = []
    for item in result:
        verts, faces = item[0], item[1]
        hull = trimesh.Trimesh(verts, faces).convex_hull  # guarantee convex + closed
        if hull.volume > 1e-12:
            parts.append(hull)
    if not parts:
        warn("Convex decomposition produced nothing usable; falling back to a single convex hull.")
        parts = [mesh.convex_hull]
    return parts


def shell_mass_properties(mesh, mass_kg):
    """Mass spread evenly over the surface (hollow objects: footballs, bottles, cans)."""
    a = mesh.area_faces
    c = mesh.triangles_center
    m = mass_kg * a / a.sum()
    com = (m[:, None] * c).sum(0) / mass_kg
    r = c - com
    inertia = (m[:, None, None] * ((r * r).sum(1)[:, None, None] * np.eye(3)
                                   - r[:, :, None] * r[:, None, :])).sum(0)
    vol = mesh.volume if mesh.is_watertight else mesh.convex_hull.volume
    return dict(source="the surface (hollow shell)", volume=vol, density=mass_kg / vol,
                com=com, inertia=inertia)


def mass_properties(mesh, parts, mass_kg):
    """Uniform-density mass properties. Uses the closed scan if possible, else the convex parts."""
    if mesh.is_watertight and mesh.volume > 0:
        source, bodies = "the closed, full-resolution scan", [mesh]
    else:
        hull = mesh.convex_hull
        if sum(p.volume for p in parts) < 0.6 * hull.volume:
            # Pieces came out as a hollow shell; the overall hull is the safer estimate
            # (exact for convex shapes, an overestimate of volume for concave ones).
            source, bodies = "the overall convex hull (approximate; scan isn't closed)", [hull]
        else:
            source, bodies = "convex parts (scan mesh isn't watertight)", parts

    volume = sum(b.volume for b in bodies)
    density = mass_kg / volume
    com = sum(b.volume * b.center_mass for b in bodies) / volume

    inertia = np.zeros((3, 3))
    for b in bodies:
        b = b.copy()
        b.density = density
        I_local = b.moment_inertia                     # about b's own center of mass
        d = b.center_mass - com                        # parallel-axis shift to overall COM
        inertia += I_local + b.mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return dict(source=source, volume=volume, density=density, com=com, inertia=inertia)


def similarity_transform(A, B):
    """4x4 transform (rotation, uniform scale, translation) that maps points A onto B."""
    ca, cb = A.mean(0), B.mean(0)
    A0, B0 = A - ca, B - cb
    U, S, Vt = np.linalg.svd(B0.T @ A0)
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    sc = (S * np.diag(D)).sum() / (A0 ** 2).sum()
    T = np.eye(4); T[:3, :3] = sc * R; T[:3, 3] = cb - sc * R @ ca
    return T


def load_textured(path):
    """The scan's own texture-mapped mesh, if it has one: (vertices, faces, uv, PIL image)."""
    try:
        m = trimesh.load(path, force="mesh", process=False)
        uv = getattr(m.visual, "uv", None)
        mat = getattr(m.visual, "material", None)
        img = getattr(mat, "image", None) or getattr(mat, "baseColorTexture", None)
        if uv is None or img is None or len(uv) != len(m.vertices):
            return None
        return np.asarray(m.vertices, float), np.asarray(m.faces), np.asarray(uv, float), img
    except Exception:
        return None


def write_textured_obj(path, V, F, UV, mtl_name):
    lines = [f"mtllib {mtl_name}.mtl", f"usemtl {mtl_name}"]
    lines += [f"v {a:.6f} {b:.6f} {c:.6f}" for a, b, c in V]
    lines += [f"vt {u:.6f} {v:.6f}" for u, v in UV]
    lines += [f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}" for a, b, c in F]
    Path(path).write_text("\n".join(lines) + "\n")


def fmt(v):
    return " ".join(f"{x:.6g}" for x in np.ravel(v))


# ----------------------------------------------------------------------------- writers

def write_mjcf(out, name, n_parts, mass_kg, props, friction, half_height, textured=False,
               rolling=0.002):
    I = props["inertia"]
    full = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
    assets = [f'    <mesh name="{name}_visual" file="meshes/{name}_visual.obj" inertia="shell"/>']
    if textured:
        assets += [f'    <texture name="{name}_tex" type="2d" file="meshes/{name}_texture.png"/>',
                   f'    <material name="{name}_mat" texture="{name}_tex" specular="0.1"/>']
        look = f'material="{name}_mat"'
    else:
        look = 'rgba="0.75 0.75 0.75 1"'
    geoms = [f'      <geom name="{name}_visual" type="mesh" mesh="{name}_visual" '
             f'contype="0" conaffinity="0" group="2" {look}/>']
    for i in range(n_parts):
        assets.append(f'    <mesh name="{name}_col{i}" file="meshes/{name}_col{i}.obj"/>')
        geoms.append(f'      <geom name="{name}_col{i}" type="mesh" mesh="{name}_col{i}" group="3" '
                     f'condim="6" friction="{friction} 0.005 {rolling}" rgba="0.2 0.6 0.9 0.4"/>')

    obj_xml = f"""<mujoco model="{name}">
  <compiler angle="radian"/>
  <asset>
{chr(10).join(assets)}
  </asset>
  <worldbody>
    <body name="{name}" pos="0 0 {half_height + 0.05:.4f}">
      <freejoint name="{name}_free"/>
      <inertial pos="{fmt(props['com'])}" mass="{mass_kg:.6g}" fullinertia="{fmt(full)}"/>
{chr(10).join(geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    (out / f"{name}.xml").write_text(obj_xml)

    scene_xml = f"""<mujoco model="{name}_scene">
  <include file="{name}.xml"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
             width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="1 1 0.05" material="grid"/>
  </worldbody>
</mujoco>
"""
    (out / "scene.xml").write_text(scene_xml)


def write_urdf(out, name, n_parts, mass_kg, props):
    I = props["inertia"]
    cols = "\n".join(
        f"""    <collision name="col{i}">
      <geometry><mesh filename="meshes/{name}_col{i}.obj"/></geometry>
    </collision>""" for i in range(n_parts))
    urdf = f"""<?xml version="1.0"?>
<robot name="{name}">
  <link name="{name}">
    <inertial>
      <origin xyz="{fmt(props['com'])}" rpy="0 0 0"/>
      <mass value="{mass_kg:.6g}"/>
      <inertia ixx="{I[0,0]:.6g}" ixy="{I[0,1]:.6g}" ixz="{I[0,2]:.6g}"
               iyy="{I[1,1]:.6g}" iyz="{I[1,2]:.6g}" izz="{I[2,2]:.6g}"/>
    </inertial>
    <visual>
      <geometry><mesh filename="meshes/{name}_visual.obj"/></geometry>
    </visual>
{cols}
  </link>
</robot>
"""
    (out / f"{name}.urdf").write_text(urdf)


# ----------------------------------------------------------------------------- validation

def drop_test(scene_path, name):
    try:
        import mujoco
    except ImportError:
        warn("mujoco isn't installed; skipping the drop test.")
        return
    try:
        model = mujoco.MjModel.from_xml_path(str(scene_path))
    except Exception as e:
        warn(f"MuJoCo couldn't load the scene: {e}")
        return
    data = mujoco.MjData(model)
    body = model.body(name).id
    steps = int(3.0 / model.opt.timestep)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    speed = float(np.linalg.norm(data.qvel[:6]))
    com_height = float(data.xipos[body][2])
    if not np.all(np.isfinite(data.qpos)):
        warn("Drop test: simulation went unstable (NaN). Try a larger --coacd-threshold.")
    elif speed < 0.05:
        log(f"Drop test passed: settled after 3 s (residual speed {speed:.4f}).")
    else:
        warn(f"Drop test: still moving after 3 s (speed {speed:.3f}). It may be rolling "
             f"(fine for round objects) or jittering (check in the viewer).")
    if com_height < 0:
        warn("Drop test: object appears to have sunk through the floor.")


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description="RealityScan export -> MuJoCo / URDF simulation files.")
    p.add_argument("mesh", help="Path to the exported .obj (iPhone) or .glb (Android)")
    p.add_argument("--mass-g", type=float, required=True, help="Measured weight in grams")
    p.add_argument("--longest-cm", type=float, required=True,
                   help="Measured longest side in centimeters")
    p.add_argument("--name", default=None, help="Object name (default: the file name)")
    p.add_argument("--out", default=None, help="Output folder (default: <name>_sim next to the mesh)")
    p.add_argument("--target-faces", type=int, default=30000, help="Visual mesh face count")
    p.add_argument("--rolling", type=float, default=0.002,
                   help="Rolling resistance in meters (estimate): how quickly round shapes stop rolling")
    p.add_argument("--hollow", action="store_true",
                   help="Mass is in the outer shell (footballs, balls, bottles), not solid")
    p.add_argument("--no-texture", action="store_true",
                   help="Make the visual mesh gray even if the scan has a texture")
    p.add_argument("--pose", type=int, default=0,
                   help="Which resting pose to use (0 = most likely). The script lists them.")
    p.add_argument("--friction", type=float, default=0.8, help="Sliding friction coefficient")
    p.add_argument("--coacd-threshold", type=float, default=0.05,
                   help="Decomposition detail: lower = more, tighter pieces (0.02-0.1 typical)")
    p.add_argument("--max-parts", type=int, default=32, help="Max convex pieces (-1 = no limit)")
    args = p.parse_args()

    src = Path(args.mesh).expanduser().resolve()
    if not src.exists():
        sys.exit(f"File not found: {src}")
    name = (args.name or src.stem).replace(" ", "_")
    out = Path(args.out).expanduser().resolve() if args.out else src.parent / f"{name}_sim"
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    mass_kg = args.mass_g / 1000.0
    longest_m = args.longest_cm / 100.0

    log(f"Loading {src.name}")
    mesh = load_mesh(src)
    log(f"Loaded {len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces.")

    mesh = keep_largest_piece(mesh)
    area_before = mesh.area
    mesh, n_holes = close_holes(mesh)
    if n_holes:
        patched = (mesh.area - area_before) / mesh.area
        log(f"Closed {n_holes} hole(s) in the scan ({patched:.0%} of the final surface is patch).")
        if patched > 0.05:
            warn(f"{patched:.0%} of the surface had to be guessed, so a large part of the object "
                 "was never photographed (often the underside). Size, volume, and mass "
                 "properties will be unreliable. Rescan so every side is captured, e.g. with "
                 "the object propped upright, before trusting these results.")
    if not mesh.is_watertight:
        warn("The scan still isn't a closed solid (its surface is tangled somewhere). Mass "
             "properties will be approximate. Fix: Close Holes in MeshLab, or rescan.")
    before = np.asarray(mesh.vertices).copy()
    mesh = orient_and_scale(mesh, longest_m, args.pose)   # 'mesh' = closed, full-res physics mesh
    to_sim = similarity_transform(before, np.asarray(mesh.vertices))

    ext = mesh.extents
    log(f"Final size (m): {ext[0]:.4f} x {ext[1]:.4f} x {ext[2]:.4f}  "
        f"(check all three against your ruler)")

    visual = decimate(mesh, args.target_faces)          # rendering only; may not stay manifold

    log("Running convex decomposition (usually 10 s to 2 min)...")
    use_full = mesh.is_watertight and len(mesh.faces) <= 60000
    parts = convex_decomposition(mesh if use_full else visual, args.coacd_threshold,
                                 args.max_parts, remesh=not use_full)
    log(f"Collision geometry: {len(parts)} convex pieces.")

    props = shell_mass_properties(mesh, mass_kg) if args.hollow else \
        mass_properties(mesh, parts, mass_kg)
    log(f"Mass properties from {props['source']}.")
    log(f"Volume {props['volume'] * 1e6:.1f} cm^3, implied density {props['density']:.0f} kg/m^3 "
        f"(wood ~400-900, paper/books ~700-1200, plastic ~900-1400, ceramic ~1800-2400).")
    if not 100 < props["density"] < 5000:
        warn("That density is implausible. Check --longest-cm and --mass-g, or the object may "
             "be hollow (uniform density is then wrong; set inertia by hand).")

    # Write meshes
    tex = None if args.no_texture else load_textured(src)
    if tex is not None:
        V, Ft, UV, img = tex
        V = trimesh.transform_points(V, to_sim)
        # keep only textured faces that lie on the cleaned object (drops slop the physics mesh lost)
        from scipy.spatial import cKDTree
        dist, _ = cKDTree(np.asarray(mesh.vertices)).query(V[Ft].mean(1))
        Ft = Ft[dist < 0.02 * longest_m]
        write_textured_obj(out / "meshes" / f"{name}_visual.obj", V, Ft, UV, f"{name}_visual")
        (out / "meshes" / f"{name}_visual.mtl").write_text(
            f"newmtl {name}_visual\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd {name}_texture.png\n")
        img.convert("RGB").save(out / "meshes" / f"{name}_texture.png")
        log(f"Visual mesh: the scan's own textured surface ({len(Ft):,} faces, full detail).")
    else:
        visual.export(out / "meshes" / f"{name}_visual.obj", include_texture=False)
    for i, part in enumerate(parts):
        part.export(out / "meshes" / f"{name}_col{i}.obj")

    write_mjcf(out, name, len(parts), mass_kg, props, args.friction, ext[2] / 2,
               textured=tex is not None, rolling=args.rolling)
    write_urdf(out, name, len(parts), mass_kg, props)
    log(f"Wrote {out}/{name}.xml, scene.xml, {name}.urdf and meshes/")

    drop_test(out / "scene.xml", name)
    log(f"View it:  python3 -m mujoco.viewer --mjcf={out / 'scene.xml'}")
    log("In the viewer, turn on geom group 3 (left panel, Group enable) to see collision pieces.")


if __name__ == "__main__":
    main()
