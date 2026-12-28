#!/usr/bin/env python3
"""articulated_probe.py - inspect articulated USD assets inside Isaac Sim (Kit running, so pxr + PhysxSchema exist).

Reports for each asset: rigid bodies, joints (type, axis, limits, drive), collision shapes (approximation, triangles),
visual meshes (triangles), materials/textures, instanceable prims. Also lists Nucleus Props folders whose names suggest
drawers/cabinets, and prints the PhysxMimicJointAPI schema (to author the drawer's half-speed slide rail for PhysX).

    isaaclab.sh -p benchmarks/articulated_probe.py --out results/articulated_probe.json [--usd extra.usd ...]
"""
import argparse, json
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--usd', nargs='*', default=[])
AppLauncher.add_app_launcher_args(p); args = p.parse_args()
args.headless = True
app = AppLauncher(args).app

from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
import omni.client
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

def tri_count(mesh):
    fvc = mesh.GetFaceVertexCountsAttr().Get() or []
    return int(sum(max(0, c - 2) for c in fvc))

def inspect(path):
    st = Usd.Stage.Open(path, load=Usd.Stage.LoadAll)
    if st is None: return {'error': 'could not open'}
    r = {'bodies': [], 'joints': [], 'colliders': {}, 'visual_tris': 0, 'collision_tris': 0, 'textures': set(),
         'instanceable_prims': 0, 'n_prims': 0}
    for prim in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        r['n_prims'] += 1
        if prim.IsInstanceable(): r['instanceable_prims'] += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI): r['bodies'].append(str(prim.GetPath()))
        if prim.IsA(UsdPhysics.Joint):
            j = {'path': str(prim.GetPath()), 'type': prim.GetTypeName()}
            for a in ('physics:axis', 'physics:lowerLimit', 'physics:upperLimit'):
                at = prim.GetAttribute(a)
                if at and at.HasValue(): j[a.split(':')[1]] = at.Get()
            for name in prim.GetAppliedSchemas(): j.setdefault('schemas', []).append(name)
            for at in prim.GetAttributes():
                n = at.GetName()
                if n.startswith('drive:') or n.startswith('physxJoint') or 'mimic' in n.lower():
                    v = at.Get(); j[n] = v if isinstance(v, (int, float, str, bool)) or v is None else str(v)
            r['joints'].append(j)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            appr = 'primitive:' + prim.GetTypeName()
            if prim.IsA(UsdGeom.Mesh):
                a = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else 'none(default)'
                appr = f'mesh:{a}'; r['collision_tris'] += tri_count(UsdGeom.Mesh(prim))
            r['colliders'][appr] = r['colliders'].get(appr, 0) + 1
        elif prim.IsA(UsdGeom.Mesh):
            img = UsdGeom.Imageable(prim)
            if img.ComputePurpose() in ('default', 'render'): r['visual_tris'] += tri_count(UsdGeom.Mesh(prim))
        if prim.IsA(UsdShade.Shader):
            for inp in UsdShade.Shader(prim).GetInputs():
                v = inp.Get()
                if hasattr(v, 'path') and v.path: r['textures'].add(v.path)
    r['textures'] = sorted(r['textures'])
    mpu = UsdGeom.GetStageMetersPerUnit(st); r['meters_per_unit'] = mpu; r['up'] = UsdGeom.GetStageUpAxis(st)
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render']).ComputeWorldBound(st.GetPseudoRoot()).ComputeAlignedRange()
    r['bbox_m'] = [round((bb.GetMax()[i] - bb.GetMin()[i]) * mpu, 4) for i in range(3)]
    return r

out = {'isaac_nucleus_dir': ISAAC_NUCLEUS_DIR}
# 1) the mimic-joint schema PhysX understands
try:
    out['mimic_schema'] = {'attrs': list(PhysxSchema.PhysxMimicJointAPI.GetSchemaAttributeNames(False, 'transX')),
                           'doc': (PhysxSchema.PhysxMimicJointAPI.__doc__ or '')[:1500]}
except Exception as e:
    out['mimic_schema'] = {'error': repr(e)}
# 2) other drawer/cabinet-like assets on Nucleus
hits = []
for base in (f'{ISAAC_NUCLEUS_DIR}/Props', f'{ISAAC_NUCLEUS_DIR}/Environments'):
    res, entries = omni.client.list(base)
    out.setdefault('listed', {})[base] = [e.relative_path for e in entries] if res == omni.client.Result.OK else str(res)
    for e in (entries or []):
        if any(k in e.relative_path.lower() for k in ('cabinet', 'drawer', 'dresser', 'desk', 'kitchen', 'furniture')):
            hits.append(f'{base}/{e.relative_path}')
for h in list(hits):
    res, entries = omni.client.list(h)
    if res == omni.client.Result.OK:
        hits += [f'{h}/{e.relative_path}' for e in entries if e.relative_path.endswith(('.usd', '.usda', '.usdc'))]
out['candidate_assets'] = hits
# 3) inspect Sektion + anything passed in + any candidate usd files
paths = [f'{ISAAC_NUCLEUS_DIR}/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd'] + args.usd
paths += [h for h in hits if h.endswith(('.usd', '.usda', '.usdc')) and h not in paths][:8]
out['assets'] = {}
for pth in paths:
    try: out['assets'][pth] = inspect(pth)
    except Exception as e: out['assets'][pth] = {'error': repr(e)}
json.dump(out, open(args.out, 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str)[:20000])
app.close()
