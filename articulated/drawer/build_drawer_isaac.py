#!/usr/bin/env python3
"""build_drawer_isaac.py - Isaac Sim / PhysX versions of the RoboSimStudio drawer twin, for the 1k-env benchmark.

One source of truth: the panel list, masses and joint layout come from the twin's build_drawer_usd.py (imported,
not copied). What changes here is only how the asset is packaged for PhysX at scale:

  variant   collision                          visual                                                      instanced
  boxes     the twin's 25 box panels (Cube)    the same Cubes, flat colours (the twin as-is)               no
  real_hi   the same 25 boxes, invisible       per body & material ONE merged mesh: rounded panels (2 mm    yes
                                               radius), 48-sided bar pulls, photo textures 2048 px
  real_lo   the same 25 boxes, invisible       merged meshes: sharp boxes, 8-sided pulls, textures 512 px  yes

Physics is identical across variants by construction (same colliders, same authored mass/COM/inertia), so any
throughput difference is packaging/visual cost. 'Instanced' = each body's visuals and collisions are references to a
prototype file marked instanceable, the layout Isaac's own *_instanceable.usd assets use: 1k clones share one copy.

PhysX specifics (the twin targets Newton/MuJoCo):
  - the rail follows the drawer at half speed via PhysxMimicJointAPI (gearing -0.5) instead of NewtonMimicAPI;
  - mjc:* limit attributes are dropped (PhysX limits are hard);
  - the articulation root is on the cabinet body (Isaac Lab 2.3 fix_root_link requirement); the body is left free in the file: the benchmark fixes it (ArticulationRootPropertiesCfg.fix_root_link).

    PYTHONPATH=/oscar/scratch/rkher1/isaac/usdcore /oscar/scratch/rkher1/v2m/.venv/bin/python build_drawer_isaac.py --out usd
"""
import argparse, json, os, sys
import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

# the twin's builder: in this repo at ../drawer_twin; on Oscar also in the RoboSimStudio checkout; or $DRAWER_TWIN
_here = os.path.dirname(os.path.abspath(__file__))
TWIN = os.environ.get('DRAWER_TWIN') or next(
    (d for d in (os.path.join(_here, '..', 'drawer_twin'), '/oscar/scratch/rkher1/robosimstudio/examples/live/twins/drawer')
     if os.path.exists(os.path.join(d, 'build_drawer_usd.py'))), None)
sys.path.insert(0, TWIN)
import build_drawer_usd as twin   # noqa: E402  (P, drawer_parts, rail_parts, cabinet_parts, mass_props, principal, box)

HERE = os.path.dirname(os.path.abspath(__file__))
LODS = {'real_hi': dict(round_r=0.002, round_sub=2, cyl_sec=48, tex=2048),
        'real_lo': dict(round_r=0.0, round_sub=0, cyl_sec=8, tex=512)}

# material of each panel, by name (everything else: laminate)
STEEL = ('slide', 'pull')
MAPLE = ('side_l', 'side_r', 'box_front', 'box_back', 'bottom')     # drawer box only (checked per body below)
BLACK = ('counter', 'toe_kick')


def material_of(body, name):
    if any(k in name for k in STEEL): return 'steel'
    if name in BLACK: return 'black'
    if body == 'drawer' and name in MAPLE: return 'maple'
    return 'laminate'


# ----------------------------------------------------------------------------------------------- geometry
def panel_mesh(c, s, r, sub):
    """A box panel (centre c, full size s); rounded edges of radius r as the hull of 8 corner spheres."""
    if r <= 0 or min(s) <= 2.5 * r:
        m = trimesh.creation.box(extents=s)
    else:
        ball = trimesh.creation.icosphere(subdivisions=sub, radius=r)
        half = np.asarray(s) / 2 - r
        pts = np.concatenate([ball.vertices + half * np.array(sg) for sg in np.array(np.meshgrid(*[[-1, 1]] * 3)).T.reshape(-1, 3)])
        m = trimesh.convex.convex_hull(pts)
    m.apply_translation(c)
    return m


def pull_meshes(part, sec):
    """The bar pull as cylinders: replaces the box approximation of bar and posts (visual only)."""
    c, s = part['c'], part['s']
    ax = int(np.argmax(s)); r = float(np.min(s)) / 2
    m = trimesh.creation.cylinder(radius=r, height=float(s[ax]), sections=sec)
    if ax == 0: m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    if ax == 1: m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    m.apply_translation(c)
    return m


def triplanar_uv(m, size_m, grain_axis):
    """Face-varying UVs: each triangle is projected on the plane its normal faces most; texture repeats every
    size_m (metres). grain_axis = the world axis the photo's vertical (laminate) / horizontal (maple) grain follows."""
    n = np.abs(m.face_normals); dom = n.argmax(1)
    P = m.vertices[m.faces]                                   # (F, 3, 3)
    uv = np.zeros(P.shape[:2] + (2,))
    for d in range(3):
        sel = dom == d
        others = [a for a in range(3) if a != d]
        # put the grain axis on v (laminate) when it is one of the two in-plane axes
        if grain_axis in others: others = [a for a in others if a != grain_axis] + [grain_axis]
        uv[sel, :, 0] = P[sel][:, :, others[0]] / size_m[0]
        uv[sel, :, 1] = P[sel][:, :, others[1]] / size_m[1]
    return uv.reshape(-1, 2)


# ----------------------------------------------------------------------------------------------- USD helpers
def write_mesh(stage, path, m, uv=None):
    um = UsdGeom.Mesh.Define(stage, path)
    um.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(m.vertices.astype(np.float32)))
    um.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(m.faces)))
    um.CreateFaceVertexIndicesAttr(Vt.IntArray(m.faces.ravel().tolist()))
    um.CreateSubdivisionSchemeAttr('none')
    if uv is not None:
        pv = UsdGeom.PrimvarsAPI(um).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        pv.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
    return um


def make_material(stage, path, kind, tex_dir, tex_px, man):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + '/pbr'); sh.CreateIdAttr('UsdPreviewSurface')
    props = {'steel': (0.35, 1.0, (0.70, 0.70, 0.72)), 'black': (0.25, 0.0, (0.03, 0.03, 0.03)),
             'laminate': (0.55, 0.0, None), 'maple': (0.6, 0.0, None)}[kind]
    sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(props[0])
    sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(props[1])
    if props[2] is None:
        tname = 'laminate_front' if kind == 'laminate' else 'maple'
        rd = UsdShade.Shader.Define(stage, path + '/st'); rd.CreateIdAttr('UsdPrimvarReader_float2')
        rd.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        tx = UsdShade.Shader.Define(stage, path + '/tex'); tx.CreateIdAttr('UsdUVTexture')
        # relative to the prototype file (usd/ -> ../textures/), so the asset works wherever the repo is cloned
        tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(os.path.join(tex_dir, man[tname]['files'][str(tex_px)]))
        tx.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('mirror')
        tx.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('mirror')
        tx.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result')
        sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), 'rgb')
    else:
        sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*props[2]))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
    return mat


def author_mass(prim, parts):
    m, com, inertia = twin.mass_props(parts)
    vals, q = twin.principal(inertia)
    ma = UsdPhysics.MassAPI.Apply(prim)
    ma.CreateMassAttr(float(m)); ma.CreateCenterOfMassAttr(Gf.Vec3f(*com.tolist()))
    ma.CreateDiagonalInertiaAttr(Gf.Vec3f(*vals.tolist())); ma.CreatePrincipalAxesAttr(Gf.Quatf(q))
    return dict(mass=float(m), com=com.tolist(), principal=vals.tolist())


def add_cubes(stage, root, parts, collide, visible, colored=True):
    for part in parts:
        cube = UsdGeom.Cube.Define(stage, f"{root}/{part['name']}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*part['c'].tolist())); cube.AddScaleOp().Set(Gf.Vec3f(*part['s'].tolist()))
        if colored: cube.CreateDisplayColorAttr([Gf.Vec3f(*part['color'])])
        if collide:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateDensityAttr(0.0)   # body mass is authored on the body
        if not visible: cube.CreatePurposeAttr(UsdGeom.Tokens.guide)        # colliders: never rendered


# ----------------------------------------------------------------------------------------------- layout
def layout(p):
    front_z0 = p['cab_h'] - p['gap'] - p['front_h']
    drawer_box_z0 = front_z0 + p['front_h'] - p['box_drop'] - p['box_h']
    cab, _ = twin.cabinet_parts(p, drawer_box_z0)
    door_h = front_z0 - p['gap'] - p['toe_h']
    cab.append(twin.box('door', (p['front_t'] / 2, 0, p['toe_h'] + door_h / 2), (p['front_t'], p['front_w'], door_h),
                        p['rho_front'], color=(0.86, 0.78, 0.62)))
    cab.append(twin.box('door_pull', (p['front_t'] + p['pull_standoff'] / 2, p['front_w'] / 2 - 0.05, p['toe_h'] + door_h - 0.12),
                        (p['pull_standoff'], p['pull_d'], p['pull_len']), mass=p['pull_kg'], color=(0.72, 0.72, 0.74)))
    rail_z = drawer_box_z0 + p['box_h'] / 2
    bodies = {'cabinet': ((0, 0, 0), cab), 'drawer': ((0, 0, front_z0), twin.drawer_parts(p)),
              'rail': ((0, 0, 0), twin.rail_parts(p, rail_z))}
    return bodies, front_z0


def visual_meshes(body, parts, lod, man):
    """{material: one merged trimesh (+ uv)} for one body at one LOD."""
    groups = {}
    for part in parts:
        kind = material_of(body, part['name'])
        if 'pull' in part['name']:
            m = pull_meshes(part, lod['cyl_sec'])
        else:
            m = panel_mesh(part['c'], part['s'], lod['round_r'], lod['round_sub'])
        groups.setdefault(kind, []).append(m)
    out = {}
    for kind, ms in groups.items():
        m = trimesh.util.concatenate(ms)
        uv = None
        if kind == 'laminate': uv = triplanar_uv(m, man['laminate_front']['size_m'], grain_axis=2)   # grain vertical
        if kind == 'maple': uv = triplanar_uv(m, man['maple']['size_m'], grain_axis=-1)              # grain along depth (u = x)
        out[kind] = (m, uv)
    return out


def write_prototypes(path, bodies, lod, tex_dir, man):
    """One file holding, per body, an instanceable visual prototype and a collision prototype."""
    st = Usd.Stage.CreateNew(path); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
    stats = {}
    for body, (_, parts) in bodies.items():
        vroot = f'/{body}_visuals'; UsdGeom.Xform.Define(st, vroot)
        tris = 0
        for kind, (m, uv) in visual_meshes(body, parts, lod, man).items():
            um = write_mesh(st, f'{vroot}/{kind}', m, uv)
            mat = make_material(st, f'{vroot}/Looks/{kind}', kind, tex_dir, lod['tex'], man)
            UsdShade.MaterialBindingAPI.Apply(um.GetPrim()).Bind(mat)
            tris += len(m.faces)
        croot = f'/{body}_collisions'; UsdGeom.Xform.Define(st, croot)
        add_cubes(st, croot, parts, collide=True, visible=False, colored=False)
        stats[body] = {'visual_tris': tris, 'visual_meshes': len(visual_meshes(body, parts, lod, man)), 'colliders': len(parts)}
    st.GetRootLayer().Save()
    return stats


def build(variant, out_dir, p, mimic):
    bodies, front_z0 = layout(p)
    path = os.path.join(out_dir, f'drawer_{variant}.usda')
    if os.path.exists(path): os.remove(path)
    st = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0); UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, '/Cabinet'); st.SetDefaultPrim(root.GetPrim())
    rep = {'variant': variant}
    if variant != 'boxes':
        man = json.load(open(os.path.join(HERE, 'textures', 'manifest.json')))
        proto = os.path.join(out_dir, f'drawer_{variant}_proto.usda')
        if os.path.exists(proto): os.remove(proto)
        tex_rel = os.path.relpath(os.path.join(HERE, 'textures'), os.path.dirname(os.path.abspath(proto)))
        rep['bodies'] = write_prototypes(proto, bodies, LODS[variant], tex_rel, man)
    for body, (pos, parts) in bodies.items():
        bp = f'/Cabinet/{body}'
        xf = UsdGeom.Xform.Define(st, bp); xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
        if body == 'cabinet':
            # root on the root BODY (not the /Cabinet Xform): Isaac Lab 2.3's fix_root_link needs a rigid body there
            UsdPhysics.ArticulationRootAPI.Apply(xf.GetPrim())
        rep.setdefault('mass', {})[body] = author_mass(xf.GetPrim(), parts)
        if variant == 'boxes':
            add_cubes(st, bp, parts, collide=True, visible=True)
        else:
            for sub in ('visuals', 'collisions'):
                q = UsdGeom.Xform.Define(st, f'{bp}/{sub}').GetPrim()
                q.GetReferences().AddReference(os.path.basename(proto), f'/{body}_{sub}')
                q.SetInstanceable(True)
    jd = twin.prismatic(st, '/Cabinet/joints/drawer', '/Cabinet/cabinet', '/Cabinet/drawer', (0.0, 0.0, front_z0), 0.0, p['travel'])
    jr = twin.prismatic(st, '/Cabinet/joints/rail', '/Cabinet/cabinet', '/Cabinet/rail', (0.0, 0.0, 0.0), 0.0, p['travel'] / 2)
    for j in (jd, jr):                                      # PhysX limits are hard: drop the MuJoCo soft-limit tuning
        for a in ('mjc:solreflimit', 'mjc:solimplimit'): j.GetPrim().RemoveProperty(a)
    mimic(jr.GetPrim(), jd.GetPrim())
    fp = UsdPhysics.FilteredPairsAPI.Apply(st.GetPrimAtPath('/Cabinet/drawer'))
    fp.CreateFilteredPairsRel().SetTargets(['/Cabinet/cabinet', '/Cabinet/rail'])
    fr = UsdPhysics.FilteredPairsAPI.Apply(st.GetPrimAtPath('/Cabinet/rail'))
    fr.CreateFilteredPairsRel().SetTargets(['/Cabinet/cabinet'])
    st.GetRootLayer().Save()
    rep.update(file=os.path.relpath(path, HERE), travel=p['travel'], front_z0=front_z0,
               handle_point=[p['front_t'] + p['pull_standoff'] + p['pull_d'] / 2, 0.0, front_z0 + p['front_h'] / 2])
    return rep


def physx_mimic(rail, drawer, axis_token='transX'):
    """q_rail = 0.5 * q_drawer as a PhysX mimic joint. PhysX's constraint is q + gearing * q_ref + offset = 0,
    so gearing = -0.5 (Isaac's URDF importer writes gearing = -multiplier the same way).
    Written as raw attributes: usd-core has no PhysxSchema. Names checked against Isaac Sim 6.1 by
    benchmarks/articulated_probe.py (results/articulated_probe.json, mimic_schema)."""
    inst = f'PhysxMimicJointAPI:{axis_token}'
    rail.AddAppliedSchema(inst)
    rail.CreateRelationship(f'physxMimicJoint:{axis_token}:referenceJoint').SetTargets([drawer.GetPath()])
    rail.CreateAttribute(f'physxMimicJoint:{axis_token}:referenceJointAxis', Sdf.ValueTypeNames.Token).Set(axis_token)
    rail.CreateAttribute(f'physxMimicJoint:{axis_token}:gearing', Sdf.ValueTypeNames.Float).Set(-0.5)
    rail.CreateAttribute(f'physxMimicJoint:{axis_token}:offset', Sdf.ValueTypeNames.Float).Set(0.0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'usd'))
    ap.add_argument('--variants', nargs='*', default=['boxes', 'real_hi', 'real_lo'])
    ap.add_argument('--mimic-axis', default='transX', help='PhysxMimicJointAPI instance token for a prismatic X joint')
    ap.add_argument('--overrides', default=None, help='JSON dict of twin parameter overrides (e.g. a measured front_w)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p = dict(twin.P); p.update(json.loads(a.overrides) if a.overrides else {}); p['travel'] = p.get('travel_override', p['slide_len'])
    reports = {v: build(v, a.out, p, lambda r, d: physx_mimic(r, d, a.mimic_axis)) for v in a.variants}
    json.dump(reports, open(os.path.join(a.out, 'index.json'), 'w'), indent=1)
    for v, r in reports.items():
        print(v, {b: s for b, s in r.get('bodies', {}).items()} or '(boxes)', 'masses', {b: round(m['mass'], 3) for b, m in r['mass'].items()})
