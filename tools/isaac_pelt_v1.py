#!/usr/bin/env python3
"""
isaac_pelt_v1.py - the ORIGINAL version of isaac_pelt.py, kept to reproduce the first videos.
It has the camera bug (USD's default 1 m near clip slices objects) and renders 2 passes per frame.
Use isaac_pelt.py for new videos. Frames go to <name>_isaac_v1 so nothing is overwritten.

Reads an object folder made by our tools (make_box_object.py, scan_to_sim.py, make_ball_object.py)
and takes mass, centre of mass, inertia and friction from its MuJoCo file, so both simulators
use the same physical properties.

Run on Oscar (inside a GPU session), from the robot_sim_assets folder:
    ~/scratch/isaac/isaac.sh tools/isaac_pelt.py objects/football
    ~/scratch/isaac/isaac.sh tools/isaac_pelt.py objects/football --spread-deg 40 --out football_oneside

Frames are saved as PNGs in the output folder; see the end of this file's output for how to
turn them into an MP4.

Written for Isaac Sim 6.1 (isaacsim.core.experimental + Replicator). Scene construction uses
plain USD physics schemas, which are stable across versions.
"""

import argparse
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np


# ----------------------------------------------------------------------------- object folder

def parse_object(obj_dir, name):
    """Read the object's MuJoCo file: body pose, inertial, visual mesh/texture, collision geoms."""
    root = ET.parse(os.path.join(obj_dir, f"{name}.xml")).getroot()
    meshes = {m.get("name"): m.get("file") for m in root.iter("mesh")}
    textures = {t.get("name"): t.get("file") for t in root.iter("texture")}
    materials = {m.get("name"): m.get("texture") for m in root.iter("material")}
    body = next(b for b in root.iter("body") if b.get("name") == name)
    inertial = body.find("inertial")
    info = dict(
        pos=np.array([float(v) for v in body.get("pos", "0 0 0").split()]),
        mass=float(inertial.get("mass")),
        com=np.array([float(v) for v in inertial.get("pos", "0 0 0").split()]),
        visual=None, texture=None, collisions=[], friction=0.6)
    if inertial.get("fullinertia"):
        a = [float(v) for v in inertial.get("fullinertia").split()]
        info["inertia"] = np.array([[a[0], a[3], a[4]], [a[3], a[1], a[5]], [a[4], a[5], a[2]]])
    else:
        info["inertia"] = np.diag([float(v) for v in inertial.get("diaginertia").split()])
    for g in body.findall("geom"):
        is_visual = g.get("contype") == "0" and g.get("conaffinity") == "0"
        if is_visual and g.get("type") == "mesh":
            info["visual"] = os.path.join(obj_dir, meshes[g.get("mesh")])
            mat = g.get("material")
            if mat and materials.get(mat):
                info["texture"] = os.path.join(obj_dir, textures[materials[mat]])
            continue
        if is_visual:
            continue
        if g.get("friction"):
            info["friction"] = float(g.get("friction").split()[0])
        t = g.get("type", "sphere")
        size = [float(v) for v in g.get("size", "0").split()]
        if t == "mesh":
            info["collisions"].append(("mesh", os.path.join(obj_dir, meshes[g.get("mesh")])))
        elif t == "box":
            info["collisions"].append(("box", np.array(size[:3])))
        elif t == "sphere":
            info["collisions"].append(("sphere", size[0]))
        elif t == "capsule":
            ft = [float(v) for v in g.get("fromto").split()]
            info["collisions"].append(("capsule", (np.array(ft[:3]), np.array(ft[3:]), size[0])))
    return info


def read_obj(path):
    """Minimal OBJ reader: vertices, faces, and per-vertex UVs when present."""
    V, VT, F, FT = [], [], [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                VT.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("f "):
                parts = [p.split("/") for p in line.split()[1:]]
                idx = [int(p[0]) - 1 for p in parts]
                tix = [int(p[1]) - 1 if len(p) > 1 and p[1] else -1 for p in parts]
                for k in range(1, len(idx) - 1):           # fan-triangulate polygons
                    F.append([idx[0], idx[k], idx[k + 1]])
                    FT.append([tix[0], tix[k], tix[k + 1]])
    V, F, FT = np.array(V), np.array(F, int), np.array(FT, int)
    uv = None
    if VT and (FT >= 0).all():
        uv = np.array(VT)[FT.ravel()]                       # face-varying UVs
    return V, F, uv


# ----------------------------------------------------------------------------- USD scene

def quat_from_matrix(R):
    """(w, x, y, z) from a proper rotation matrix."""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return w, x, y, z


def physics_material(stage, path, friction, restitution):
    from pxr import UsdShade, UsdPhysics
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction)
    api.CreateRestitutionAttr(restitution)
    return mat


def bind_physics(prim, mat):
    from pxr import UsdShade
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def add_mesh(stage, path, V, F, uv=None):
    from pxr import UsdGeom, Vt, Gf, Sdf
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.ravel().astype(np.int32)))
    m.CreateSubdivisionSchemeAttr("none")
    lo, hi = V.min(0), V.max(0)
    m.CreateExtentAttr([Gf.Vec3f(*lo.astype(float)), Gf.Vec3f(*hi.astype(float))])
    if uv is not None:
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                  UsdGeom.Tokens.faceVarying)
        pv.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
    return m


def textured_material(stage, path, texture_file):
    from pxr import UsdShade, Sdf
    mat = UsdShade.Material.Define(stage, path)
    pbr = UsdShade.Shader.Define(stage, path + "/PBR")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
    reader = UsdShade.Shader.Define(stage, path + "/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/tex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(os.path.abspath(texture_file))
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    return mat


def build_object(stage, info, root="/World/object", restitution=0.3):
    """The object as one rigid body: textured visual mesh + invisible collision shapes."""
    from pxr import UsdGeom, UsdPhysics, UsdShade, Gf
    body = UsdGeom.Xform.Define(stage, root)
    body.AddTranslateOp().Set(Gf.Vec3d(*info["pos"].astype(float)))
    prim = body.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(info["mass"])
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*info["com"].astype(float)))
    evals, evecs = np.linalg.eigh(info["inertia"])
    if np.linalg.det(evecs) < 0:
        evecs[:, 0] *= -1
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*np.maximum(evals, 1e-9).astype(float)))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(*[float(v) for v in quat_from_matrix(evecs)]))

    V, F, uv = read_obj(info["visual"])
    vis = add_mesh(stage, root + "/visual", V, F, uv if info["texture"] else None)
    if info["texture"]:
        UsdShade.MaterialBindingAPI.Apply(vis.GetPrim()).Bind(
            textured_material(stage, root + "/look", info["texture"]))
    else:
        vis.CreateDisplayColorAttr([Gf.Vec3f(0.75, 0.75, 0.75)])

    pmat = physics_material(stage, root + "/physics_material", info["friction"], restitution)
    for i, (kind, data) in enumerate(info["collisions"]):
        path = f"{root}/collision_{i}"
        if kind == "mesh":
            cv, cf, _ = read_obj(data)
            g = add_mesh(stage, path, cv, cf)
            UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr("convexHull")
        elif kind == "box":
            g = UsdGeom.Cube.Define(stage, path); g.CreateSizeAttr(2.0)
            g.AddScaleOp().Set(Gf.Vec3f(*data.astype(float)))
        elif kind == "sphere":
            g = UsdGeom.Sphere.Define(stage, path); g.CreateRadiusAttr(float(data))
        elif kind == "capsule":
            a, b, r = data
            mid, axis = (a + b) / 2, b - a
            L = float(np.linalg.norm(axis))
            g = UsdGeom.Capsule.Define(stage, path)
            g.CreateRadiusAttr(float(r)); g.CreateHeightAttr(L); g.CreateAxisAttr("Z")
            z = axis / max(L, 1e-12); x = np.cross([0, 0, 1.0], z)
            if np.linalg.norm(x) < 1e-9:
                x = np.array([1.0, 0, 0])
            x /= np.linalg.norm(x); y = np.cross(z, x)
            g.AddTranslateOp().Set(Gf.Vec3d(*mid.astype(float)))
            g.AddOrientOp().Set(Gf.Quatf(*[float(v) for v in quat_from_matrix(np.stack([x, y, z], 1))]))
        UsdPhysics.CollisionAPI.Apply(g.GetPrim())
        g.CreatePurposeAttr("guide")                       # collision only, not rendered
        bind_physics(g.GetPrim(), pmat)
    return root


def build_spheres(stage, n, radius, mass, park_at=40.0):
    """Spheres parked far away on the ground, out of view, until each is thrown."""
    from pxr import UsdGeom, UsdPhysics, Gf
    colors = [(0.90, 0.25, 0.20), (0.95, 0.65, 0.15), (0.25, 0.55, 0.90),
              (0.55, 0.30, 0.80), (0.20, 0.70, 0.45), (0.95, 0.95, 0.95)]
    pmat = physics_material(stage, "/World/sphere_material", 0.6, 0.5)
    paths = []
    for i in range(n):
        p = f"/World/ball_{i}"
        s = UsdGeom.Sphere.Define(stage, p)
        s.CreateRadiusAttr(radius)
        s.CreateDisplayColorAttr([Gf.Vec3f(*colors[i % len(colors)])])
        s.AddTranslateOp().Set(Gf.Vec3d(park_at + 0.1 * (i % 10), park_at + 0.1 * (i // 10), radius))
        prim = s.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        bind_physics(prim, pmat)
        paths.append(p)
    return paths


def look_at_matrix(eye, target):
    """USD camera transform (camera looks along -Z with +Y up) placed at eye, aimed at target."""
    from pxr import Gf
    f = np.asarray(target, float) - np.asarray(eye, float); f /= np.linalg.norm(f)
    z = -f
    x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4); M[0, :3], M[1, :3], M[2, :3], M[3, :3] = x, y, z, eye   # row-vector convention
    return Gf.Matrix4d(*M.ravel().tolist())


# ----------------------------------------------------------------------------- simulation

def main():
    p = argparse.ArgumentParser(description="Pelt an object with spheres in Isaac Sim.")
    p.add_argument("object_dir")
    p.add_argument("--name", default=None)
    p.add_argument("--out", default=None, help="Output folder for frames (default <name>_isaac)")
    p.add_argument("--n-spheres", type=int, default=40)
    p.add_argument("--duration", type=float, default=8.0)
    p.add_argument("--radius-cm", type=float, default=2.0)
    p.add_argument("--sphere-mass-g", type=float, default=100.0)
    p.add_argument("--flight-time", type=float, default=0.22)
    p.add_argument("--spread-deg", type=float, default=360)
    p.add_argument("--restitution", type=float, default=0.3,
                   help="Object bounciness, 0-1 (use the ball's COR, e.g. 0.55 for the baseball)")
    p.add_argument("--subframes", type=int, default=2,
                   help="Render passes averaged per frame: more = less grain, slower (2 is very grainy)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--physics-hz", type=int, default=240)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    obj_dir = os.path.abspath(args.object_dir)
    name = args.name or os.path.basename(obj_dir.rstrip("/"))
    out = os.path.abspath(args.out or f"{name}_isaac_v1")
    os.makedirs(out, exist_ok=True)
    info = parse_object(obj_dir, name)
    print(f"[isaac_pelt] {name}: mass {info['mass']:.3f} kg, {len(info['collisions'])} collision shapes, "
          f"texture {'yes' if info['texture'] else 'no'}")

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": args.width, "height": args.height})

    import omni.usd
    import omni.replicator.core as rep
    from pxr import UsdGeom, UsdLux, UsdPhysics, Gf
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.experimental.objects import GroundPlane
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager

    stage_utils.create_new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    rep.orchestrator.set_capture_on_play(False)

    scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(9.81)
    try:
        from pxr import PhysxSchema
        PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateTimeStepsPerSecondAttr(args.physics_hz)
    except Exception as e:
        print(f"[isaac_pelt] note: could not set physics rate ({e}); using the default")

    GroundPlane("/World/groundPlane", sizes=100.0, colors=np.array([0.8, 0.8, 0.78]))
    UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(800)
    sun = UsdLux.DistantLight.Define(stage, "/World/sun"); sun.CreateIntensityAttr(2500)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-35, 20, 0))

    obj_path = build_object(stage, info, restitution=args.restitution)
    ball_paths = build_spheres(stage, args.n_spheres, args.radius_cm / 100, args.sphere_mass_g / 1000)

    cam = UsdGeom.Camera.Define(stage, "/World/camera")
    cam.CreateFocalLengthAttr(24.0)
    cam_op = cam.AddTransformOp()
    rp = rep.create.render_product("/World/camera", resolution=(args.width, args.height))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach(rp)

    try:
        SimulationManager.set_physics_dt(1.0 / args.physics_hz)
    except Exception as e:
        print(f"[isaac_pelt] note: set_physics_dt failed ({e})")
    SimulationManager.initialize_physics()
    obj = RigidPrim(obj_path)
    balls = [RigidPrim(bp) for bp in ball_paths]

    rng = np.random.default_rng(args.seed)
    try:
        dt = float(SimulationManager.get_physics_dt())
    except Exception:
        dt = 1.0 / args.physics_hz
    print(f"[isaac_pelt] physics step {dt * 1000:.2f} ms")
    first, last = 0.7, max(args.duration - 1.5, 0.8)
    launch_times = np.linspace(first, last, args.n_spheres)
    g = np.array([0, 0, -9.81])
    n_frames = int(args.duration * args.fps)
    clock = {"own": 0.0, "use_sim": None}

    def sim_time():
        """The simulator's own clock if it advances, otherwise our step count."""
        if clock["use_sim"] is not False:
            try:
                st = float(SimulationManager.get_simulation_time())
                if clock["use_sim"] is None and clock["own"] > 0:
                    clock["use_sim"] = st > 0
                    print(f"[isaac_pelt] timing from {'simulator clock' if st > 0 else 'step count'}")
                if clock["use_sim"]:
                    return st
            except Exception:
                clock["use_sim"] = False
        return clock["own"]

    def obj_pos():
        pos, _ = obj.get_world_poses()
        return np.asarray(pos.numpy() if hasattr(pos, "numpy") else pos).reshape(-1, 3)[0]

    try:
        from PIL import Image

        def save_png(arr, path):
            Image.fromarray(arr).save(path)
    except ImportError:
        from omni.replicator.core.functional import write_image

        def save_png(arr, path):
            write_image(path=path, data=arr)
    nxt, look = 0, None
    settled = None
    for frame in range(n_frames):
        frame_end = (frame + 1) / args.fps
        while (t := sim_time()) < frame_end:
            if settled is None and t >= first:
                settled = obj_pos()
            while nxt < len(launch_times) and t >= launch_times[nxt]:
                target = obj_pos() + rng.normal(0, 0.02, 3)
                az = np.radians(-45 + rng.uniform(-args.spread_deg / 2, args.spread_deg / 2))
                dist = rng.uniform(0.55, 0.85)
                start = target + np.array([dist * np.cos(az), dist * np.sin(az), rng.uniform(0.0, 0.12)])
                T = args.flight_time * rng.uniform(0.85, 1.15)
                vel = (target - start) / T - 0.5 * g * T
                balls[nxt].set_world_poses(positions=[start.tolist()])
                balls[nxt].set_velocities(linear_velocities=[vel.tolist()],
                                          angular_velocities=[[0.0, 0.0, 0.0]])
                nxt += 1
            SimulationManager.step()
            clock["own"] += dt
        c = obj_pos()
        look = c if look is None else 0.8 * look + 0.2 * c
        azc = math.radians(135 + 25 * frame / n_frames)
        eye = look + np.array([math.cos(azc), math.sin(azc), 0]) * 0.9 + np.array([0, 0, 0.5])
        cam_op.Set(look_at_matrix(eye, look))
        rep.orchestrator.step(rt_subframes=args.subframes, delta_time=0.0, pause_timeline=False)
        img = rgb.get_data()
        if img is not None and len(img):
            save_png(np.ascontiguousarray(np.asarray(img)[..., :3]), os.path.join(out, f"frame_{frame:04d}.png"))
        if frame % 30 == 0:
            print(f"[isaac_pelt] frame {frame}/{n_frames}, sim time {sim_time():.2f} s")

    end = obj_pos()
    moved = np.linalg.norm((end - settled)[:2]) if settled is not None else float("nan")
    print(f"[isaac_pelt] done: {n_frames} frames in {out}. Object knocked {moved * 100:.1f} cm.")
    print(f"[isaac_pelt] make the video:  python3 tools/frames_to_mp4.py {out} --fps {args.fps}")
    rep.orchestrator.wait_until_complete()
    rgb.detach()
    app.close()


if __name__ == "__main__":
    main()
