"""Build an Isaac Sim rigid-body USD for one scanned object from its URDF (objects/<name>/<name>.urdf).

    python rl/build_object_usd.py objects/joycon_v3/joycon.urdf          (inside the Isaac Lab container)

Reads the URDF's single link: mass, centre of mass and inertia, the textured visual .obj, and the collision
pieces (convex .obj meshes, each becomes a convex-hull collider, or a <box>). Writes, next to the URDF:
  usd/<name>.usd        root prim /<name>: RigidBodyAPI + MassAPI, a textured visual mesh, invisible colliders
  usd/<name>.json       rest_height (how far the origin sits above the table when the object lies at rest)
                        and the bounding box, which rl/kuka_lift_objects_env_cfg.py reads
"""

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("urdf")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt  # noqa: E402


def read_obj(path):
    """Positions, UVs and faces (lists of (v, vt) index pairs, 0-based) of a Wavefront .obj."""
    vs, vts, faces = [], [], []
    for line in open(path):
        t = line.split()
        if not t:
            continue
        if t[0] == "v":
            vs.append(tuple(map(float, t[1:4])))
        elif t[0] == "vt":
            vts.append(tuple(map(float, t[1:3])))
        elif t[0] == "f":
            face = []
            for c in t[1:]:
                parts = c.split("/")
                vi = int(parts[0])
                ti = int(parts[1]) if len(parts) > 1 and parts[1] else 0
                face.append((vi - 1 if vi > 0 else len(vs) + vi,
                             (ti - 1 if ti > 0 else len(vts) + ti) if ti else -1))
            faces.append(face)
    return vs, vts, faces


def texture_of(obj_path):
    """The map_Kd texture named by the .obj's .mtl file, if any."""
    for line in open(obj_path):
        if line.startswith("mtllib"):
            mtl = obj_path.parent / line.split(maxsplit=1)[1].strip()
            if mtl.exists():
                for m in open(mtl):
                    if m.startswith("map_Kd"):
                        return mtl.parent / m.split(maxsplit=1)[1].strip()
    return None


def add_mesh(stage, prim_path, obj_path, with_uv):
    vs, vts, faces = read_obj(obj_path)
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v) for v in vs]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in faces]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([i for f in faces for i, _ in f]))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if with_uv and vts and all(t >= 0 for f in faces for _, t in f):
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                     UsdGeom.Tokens.faceVarying)
        st.Set(Vt.Vec2fArray([Gf.Vec2f(*t) for t in vts]))
        st.SetIndices(Vt.IntArray([t for f in faces for _, t in f]))
    lo = [min(v[k] for v in vs) for k in range(3)]
    hi = [max(v[k] for v in vs) for k in range(3)]
    return mesh, lo, hi


def add_material(stage, root, texture, out_dir):
    mat = UsdShade.Material.Define(stage, f"{root}/Looks/material")
    pbr = UsdShade.Shader.Define(stage, f"{root}/Looks/material/pbr")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    if texture is None or not texture.exists():
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.6, 0.6, 0.6))
        return mat
    shutil.copy(texture, out_dir / texture.name)
    reader = UsdShade.Shader.Define(stage, f"{root}/Looks/material/st_reader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, f"{root}/Looks/material/texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{texture.name}")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    return mat


urdf = Path(args.urdf).resolve()
link = ET.parse(urdf).getroot().find("link")
name = link.get("name")
out_dir = urdf.parent / "usd"
out_dir.mkdir(exist_ok=True)
usd_path = out_dir / f"{name}.usd"

stage = Usd.Stage.CreateNew(str(usd_path))
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
root = f"/{name}"
root_prim = UsdGeom.Xform.Define(stage, root).GetPrim()
stage.SetDefaultPrim(root_prim)

# rigid body + mass (principal axes taken as the link frame: the off-diagonal terms of these scans are tiny)
UsdPhysics.RigidBodyAPI.Apply(root_prim)
inertial = link.find("inertial")
mass_api = UsdPhysics.MassAPI.Apply(root_prim)
mass_api.CreateMassAttr(float(inertial.find("mass").get("value")))
com = inertial.find("origin")
if com is not None:
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com.get("xyz", "0 0 0").split())))
I = inertial.find("inertia")
mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*(float(I.get(k)) for k in ("ixx", "iyy", "izz"))))

# visual
vis_obj = urdf.parent / link.find("visual/geometry/mesh").get("filename")
vis, vlo, vhi = add_mesh(stage, f"{root}/visual", vis_obj, with_uv=True)
UsdShade.MaterialBindingAPI.Apply(vis.GetPrim()).Bind(add_material(stage, root, texture_of(vis_obj), out_dir))

# colliders (invisible)
clo, chi = [1e9] * 3, [-1e9] * 3
for i, col in enumerate(link.findall("collision")):
    g = col.find("geometry")
    path = f"{root}/collisions/col{i}"
    if g.find("mesh") is not None:
        m, lo, hi = add_mesh(stage, path, urdf.parent / g.find("mesh").get("filename"), with_uv=False)
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        prim = m.GetPrim()
    else:   # <box size="x y z"/>, centred on the link origin
        size = list(map(float, g.find("box").get("size").split()))
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        UsdGeom.XformCommonAPI(cube).SetScale(Gf.Vec3f(*size))
        lo, hi = [-s / 2 for s in size], [s / 2 for s in size]
        prim = cube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdGeom.Imageable(prim).CreatePurposeAttr(UsdGeom.Tokens.guide)
    clo = [min(a, b) for a, b in zip(clo, lo)]
    chi = [max(a, b) for a, b in zip(chi, hi)]

stage.GetRootLayer().Save()
info = {"name": name, "usd": str(usd_path), "mass": mass_api.GetMassAttr().Get(),
        "rest_height": -clo[2],   # origin height above the table when lying in the URDF orientation
        "collision_bbox_min": clo, "collision_bbox_max": chi,
        "visual_bbox_min": vlo, "visual_bbox_max": vhi}
(out_dir / f"{name}.json").write_text(json.dumps(info, indent=2))
print(f"[build_object_usd] wrote {usd_path}\n{json.dumps(info, indent=2)}", flush=True)
app.close()
