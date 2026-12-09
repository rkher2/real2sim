#!/usr/bin/env python3
"""
object_to_usd.py - MuJoCo object (objects/<name>/<file>.xml) -> one Isaac USD rigid body, same layout as
benchmarks/variants_to_usd.py:  /Object (RigidBody + Mass) / visual (textured mesh, no collision) / collision (box or
convex-hull pieces, invisible).  Mass, COM and inertia come from the MuJoCo <inertial>; spawn height from <body pos>.
Not converted: per-geom friction (PhysX default material is used).

Needs pxr (usd-core):   RUN_SIM tools/object_to_usd.py objects/pencil objects/football ... --out usd/objects
Writes usd/objects/<name>.usda and usd/objects/index.json  {name: {"usd": path, "spawn_z": z, "size_m": longest side}}
"""
import argparse, json, os, sys, xml.etree.ElementTree as ET
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'benchmarks'))
from variants_to_usd import mesh_prim, material, read_obj          # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf               # noqa: E402


def convert(obj_dir, out_dir, visual_dir=None, suffix=''):
    xml = next(os.path.join(obj_dir, f) for f in sorted(os.listdir(obj_dir))
               if f.endswith('.xml') and f != 'scene.xml')
    root = ET.parse(xml).getroot()
    meshes = {m.get('name'): os.path.join(obj_dir, m.get('file')) for m in root.iter('mesh')}
    textures = {t.get('name'): os.path.join(obj_dir, t.get('file')) for t in root.iter('texture')}
    mats = {m.get('name'): textures.get(m.get('texture')) for m in root.iter('material')}
    body = next(b for b in root.iter('body') if b.find('freejoint') is not None)
    name = body.get('name') + suffix
    spawn_z = float(body.get('pos', '0 0 0.1').split()[2])

    ine = body.find('inertial'); mass = float(ine.get('mass'))
    com = [float(v) for v in ine.get('pos', '0 0 0').split()]
    if ine.get('fullinertia'):
        a = [float(v) for v in ine.get('fullinertia').split()]
        I = np.array([[a[0], a[3], a[4]], [a[3], a[1], a[5]], [a[4], a[5], a[2]]])
    else:
        I = np.diag([float(v) for v in ine.get('diaginertia').split()])
    w, R = np.linalg.eigh(I)
    if np.linalg.det(R) < 0: R[:, 0] *= -1
    q = Gf.Quatf(Gf.Matrix3d(*R.T.ravel().tolist()).ExtractRotation().GetQuat())

    out = os.path.join(out_dir, f'{name}.usda')
    stage = Usd.Stage.CreateNew(out); UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    prim = UsdGeom.Xform.Define(stage, '/Object'); stage.SetDefaultPrim(prim.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(prim.GetPrim())
    ma = UsdPhysics.MassAPI.Apply(prim.GetPrim()); ma.CreateMassAttr(mass); ma.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    ma.CreateDiagonalInertiaAttr(Gf.Vec3f(*w)); ma.CreatePrincipalAxesAttr(q)
    UsdGeom.Xform.Define(stage, '/Object/collision')

    size, ncol = 0.0, 0
    for g in body.findall('geom'):
        is_visual = g.get('contype') == '0' and g.get('conaffinity') == '0'
        if is_visual:
            f = os.path.abspath(meshes[g.get('mesh')])
            if visual_dir:                    # decimated visual (tools/decimate_meshlab.py); same UVs + texture
                f = os.path.abspath(os.path.join(visual_dir, os.path.basename(os.path.normpath(obj_dir)), 'visual.obj'))
            vm = mesh_prim(stage, '/Object/visual', f)
            V = read_obj(f)[0]; size = float((V.max(0) - V.min(0)).max())
            UsdShade.MaterialBindingAPI.Apply(vm.GetPrim()).Bind(
                material(stage, '/Object/Looks/mat', os.path.abspath(mats[g.get('material')]) if mats.get(g.get('material')) else None))
        elif g.get('type') == 'box':
            half = [float(v) for v in g.get('size').split()]
            cube = UsdGeom.Cube.Define(stage, f'/Object/collision/box{ncol}'); cube.CreateSizeAttr(1.0)
            xf = UsdGeom.Xformable(cube)
            xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in g.get('pos', '0 0 0').split()]))
            if g.get('quat'): xf.AddOrientOp().Set(Gf.Quatf(*[float(v) for v in g.get('quat').split()]))   # MuJoCo wxyz = Gf (real, i, j, k)
            xf.AddScaleOp().Set(Gf.Vec3f(*[2 * h for h in half]))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim()); UsdGeom.Imageable(cube).MakeInvisible(); ncol += 1
        elif g.get('type') == 'mesh':
            cm = mesh_prim(stage, f'/Object/collision/piece{ncol}', os.path.abspath(meshes[g.get('mesh')]))
            UsdPhysics.CollisionAPI.Apply(cm.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(cm.GetPrim()).CreateApproximationAttr('convexHull')
            UsdGeom.Imageable(cm).MakeInvisible(); ncol += 1
    stage.GetRootLayer().Save()
    print(f'wrote {out}: visual {f}, {ncol} collision geoms, mass {mass} kg, spawn z {spawn_z}, size {size:.3f} m')
    return name, dict(usd=os.path.abspath(out), spawn_z=spawn_z, size_m=size)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('objects', nargs='+'); ap.add_argument('--out', required=True)
    ap.add_argument('--visual-dir', help='use <dir>/<object>/visual.obj as the visual mesh (e.g. decimated_meshlab5k)')
    ap.add_argument('--suffix', default='', help='appended to the object name / USD / index key, e.g. _decimated_meshlab5k')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    idx_path = os.path.join(a.out, 'index.json')
    index = json.load(open(idx_path)) if os.path.exists(idx_path) else {}
    for o in a.objects:
        k, v = convert(o, a.out, a.visual_dir, a.suffix); index[k] = v
    json.dump(index, open(idx_path, 'w'), indent=1)


if __name__ == '__main__':
    main()
