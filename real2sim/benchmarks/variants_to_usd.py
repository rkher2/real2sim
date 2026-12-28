#!/usr/bin/env python3
"""
variants_to_usd.py - one USD rigid body per (collision, visual) variant combination, for the Isaac Lab benchmark.

Run with Isaac Sim's python (needs pxr):
    ~/scratch/isaac/isaac.sh benchmarks/variants_to_usd.py variants/book_scan --object objects/book_scan --out usd/book_scan

Each USD:  /Object (Xform, default prim; RigidBodyAPI + MassAPI from the MuJoCo file)
             /Object/visual     Mesh, UsdPreviewSurface (+ texture) - NO collision
             /Object/collision  Cube (box variant) or convex-hull Meshes - invisible, CollisionAPI
So collision and visual change independently: the benchmark swaps one while holding the other fixed.

UNTESTED in this repo's CI (written off-cluster). If an API call fails on your Isaac Sim version, fix it here.
"""
import argparse, json, os, xml.etree.ElementTree as ET
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf, Vt


def read_obj(path):
    V, VT, F, FT = [], [], [], []
    for line in open(path):
        p = line.split()
        if not p: continue
        if p[0] == 'v': V.append([float(x) for x in p[1:4]])
        elif p[0] == 'vt': VT.append([float(x) for x in p[1:3]])
        elif p[0] == 'f':
            idx = [q.split('/') for q in p[1:]]
            for k in range(1, len(idx) - 1):                     # fan-triangulate
                tri = [idx[0], idx[k], idx[k + 1]]
                F.append([int(t[0]) - 1 for t in tri])
                if len(tri[0]) > 1 and tri[0][1]: FT.append([int(t[1]) - 1 for t in tri])
    return np.array(V), np.array(VT) if VT else None, np.array(F), np.array(FT) if FT else None


def mesh_prim(stage, path, obj_file):
    V, VT, F, FT = read_obj(obj_file)
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(F.ravel().tolist()))
    m.CreateSubdivisionSchemeAttr('none')
    if VT is not None and FT is not None:
        st = UsdGeom.PrimvarsAPI(m).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set(Vt.Vec2fArray.FromNumpy(VT[FT.ravel()].astype(np.float32)))
    return m


def material(stage, path, tex_file, rgb=(0.75, 0.7, 0.6)):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + '/pbr'); sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.8)
    if tex_file:
        rd = UsdShade.Shader.Define(stage, path + '/st'); rd.CreateIdAttr('UsdPrimvarReader_float2')
        rd.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        tx = UsdShade.Shader.Define(stage, path + '/tex'); tx.CreateIdAttr('UsdUVTexture')
        tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(tex_file)
        tx.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result')
        sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), 'rgb')
    else:
        sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
    return mat


def inertial(obj_dir, name):
    root = ET.parse(os.path.join(obj_dir, f'{name}.xml')).getroot()
    ine = next(b for b in root.iter('body') if b.get('name') == name).find('inertial')
    mass = float(ine.get('mass')); com = [float(v) for v in ine.get('pos', '0 0 0').split()]
    if ine.get('fullinertia'):
        a = [float(v) for v in ine.get('fullinertia').split()]
        I = np.array([[a[0], a[3], a[4]], [a[3], a[1], a[5]], [a[4], a[5], a[2]]])
    else:
        I = np.diag([float(v) for v in ine.get('diaginertia').split()])
    w, R = np.linalg.eigh(I)
    if np.linalg.det(R) < 0: R[:, 0] *= -1
    q = Gf.Quatf(Gf.Matrix3d(*R.T.ravel().tolist()).ExtractRotation().GetQuat())
    return mass, com, w, q


def build(out, vdir, man, col, vis, phys):
    stage = Usd.Stage.CreateNew(out); UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, '/Object'); stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass, com, diag, q = phys
    ma = UsdPhysics.MassAPI.Apply(root.GetPrim()); ma.CreateMassAttr(mass); ma.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    ma.CreateDiagonalInertiaAttr(Gf.Vec3f(*diag)); ma.CreatePrincipalAxesAttr(q)
    V = man['visual'][vis]
    vm = mesh_prim(stage, '/Object/visual', os.path.abspath(os.path.join(vdir, V['file'])))
    tex = os.path.abspath(os.path.join(vdir, V['texture'])) if V.get('texture') else None
    UsdShade.MaterialBindingAPI.Apply(vm.GetPrim()).Bind(material(stage, '/Object/Looks/mat', tex))
    C = man['collision'][col]
    cg = UsdGeom.Xform.Define(stage, '/Object/collision')
    if C['type'] == 'box':
        T = np.array(C['transform']); cube = UsdGeom.Cube.Define(stage, '/Object/collision/box'); cube.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(cube); xf.AddTransformOp().Set(Gf.Matrix4d(*(T @ np.diag([*C['extents'], 1])).T.ravel().tolist()))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim()); UsdGeom.Imageable(cube).MakeInvisible()
    else:
        for i, f in enumerate(C['files']):
            cm = mesh_prim(stage, f'/Object/collision/piece{i}', os.path.abspath(os.path.join(vdir, f)))
            UsdPhysics.CollisionAPI.Apply(cm.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(cm.GetPrim()).CreateApproximationAttr('convexHull')
            UsdGeom.Imageable(cm).MakeInvisible()
    stage.GetRootLayer().Save()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('variants'); ap.add_argument('--object', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--cases', nargs='*', help='col:vis pairs; default = the isolation matrix below')
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.variants, 'manifest.json')))
    name = os.path.basename(os.path.normpath(a.object)); phys = inertial(a.object, name)
    cases = [tuple(c.split(':')) for c in a.cases] if a.cases else (
        [(c, 'box_plain') for c in man['collision']] +                       # collision sweep, visual fixed
        [('box', v) for v in man['visual']] +                                 # visual sweep, collision fixed
        [('decomp', 'scan_full'), ('decomp', 'scan_5k_t512'), ('decomp', 'scan_1k_t128')])   # end-to-end
    os.makedirs(a.out, exist_ok=True); index = {}
    for col, vis in cases:
        if vis not in man['visual'] or col not in man['collision']: continue
        f = os.path.join(a.out, f'{name}__{col}__{vis}.usda'); build(f, a.variants, man, col, vis, phys)
        index[f'{col}:{vis}'] = os.path.abspath(f); print('wrote', f)
    json.dump(index, open(os.path.join(a.out, 'index.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
