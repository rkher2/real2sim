"""Writes assets/drawer.usda: the kitchenette base cabinet and its top drawer as an articulated USD stage.

Run:  ../../../../.venv/bin/python build_drawer_usd.py   (from this folder)

Links (parent -> child):
    cabinet (root; bolted to the world by rss.articulated(fixed_base=True))
      +-- drawer  prismatic "drawer" along +X (out of the cabinet face), 0 .. TRAVEL
      +-- rail    prismatic "rail"   along +X, follows drawer at 1/2 (NewtonMimicAPI -> MuJoCo equality)

The rail is the two intermediate members of the three-member full-extension ball-bearing slides
(IMG_7260/7266): it moves half as far as the drawer. It hangs off the cabinet, coupled by the mimic,
rather than carrying the drawer, so the drawer's own coordinate is the opening the clip shows.

Frame: metres, z up, origin on the floor under the middle of the cabinet's front face (the carcass
face, behind the overlay fronts), +X out of the cabinet toward the person, +Y to the person's left.

Every number is a parameter below, with where it came from. Mass, centre of mass and inertia of each
link are computed from its panels (box primitives) and the materials' densities, then authored
explicitly with UsdPhysics.MassAPI so the importer does not recompute them from collider volumes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------------------- parameters
# Scale anchor: the bar pull is a 128 mm centre-to-centre pull; in IMG_7263 its posts are 276 px apart
# on a 1145 px wide drawer front -> front 530 mm wide; front height 405 px -> 188 mm.
P = dict(
    # drawer front (overlay panel, laminated particleboard)
    front_w=0.530, front_h=0.188, front_t=0.019,
    # drawer box (solid maple, dovetailed; 1/2" sides, 1/4" bottom), fits a 505 mm opening with 12.7 mm slides
    box_w=0.480, box_h=0.140, box_d=0.533, side_t=0.0127, bottom_t=0.0064,
    box_drop=0.030,          # box top below front top (IMG_7263: box rim sits ~30 mm under the front's top)
    # carcass (24" deep commercial base cabinet, 34.5" to the underside of a 1.25" counter)
    cab_w=0.560, cab_d=0.590, cab_h=0.876, toe_h=0.100, toe_setback=0.075, panel_t=0.019,
    counter_t=0.032, counter_overhang=0.025,
    opening_w=0.505,
    gap=0.003,               # reveal between fronts
    # pull: 128 mm c-c, 12 mm bar, 160 mm long, posts stand 30 mm off the front
    pull_cc=0.128, pull_len=0.160, pull_d=0.012, pull_standoff=0.030,
    # slides: 21" (533 mm) three-member full extension, ~0.35 kg per member
    slide_len=0.533, slide_h=0.045, slide_t=0.0127, slide_member_kg=0.35,
    # densities, kg/m^3
    rho_maple=705.0, rho_front=700.0, rho_carcass=650.0, rho_counter=2000.0,
    pull_kg=0.15,
)
LIMIT_SOLREF = (0.005, 1.0)
P["travel"] = P["slide_len"]   # full extension: the drawer moves the slide's length


def box(name, center, size, density=None, mass=None, color=(0.85, 0.75, 0.6)):
    """One axis-aligned panel: centre and full size in its body's frame, and its mass."""
    vol = float(np.prod(size))
    m = mass if mass is not None else density * vol
    return dict(name=name, c=np.asarray(center, float), s=np.asarray(size, float), m=float(m), color=color)


def drawer_parts(p):
    """The drawer link, in its own frame: origin at the box's back-bottom-centre... no: at the drawer
    front's back face centre-bottom, so the closed pose is a plain offset from the cabinet."""
    wood = (0.86, 0.70, 0.50)
    face = (0.86, 0.78, 0.62)
    steel = (0.72, 0.72, 0.74)
    fw, fh, ft = p["front_w"], p["front_h"], p["front_t"]
    bw, bh, bd, st, bt = p["box_w"], p["box_h"], p["box_d"], p["side_t"], p["bottom_t"]
    z0 = fh - p["box_drop"] - bh            # box bottom, from the front's bottom edge
    parts = [
        box("front", (ft / 2, 0, fh / 2), (ft, fw, fh), p["rho_front"], color=face),
        box("side_l", (-bd / 2, (bw - st) / 2, z0 + bh / 2), (bd, st, bh), p["rho_maple"], color=wood),
        box("side_r", (-bd / 2, -(bw - st) / 2, z0 + bh / 2), (bd, st, bh), p["rho_maple"], color=wood),
        box("box_front", (-st / 2, 0, z0 + bh / 2), (st, bw - 2 * st, bh), p["rho_maple"], color=wood),
        box("box_back", (-bd + st / 2, 0, z0 + bh / 2), (st, bw - 2 * st, bh), p["rho_maple"], color=wood),
        box("bottom", (-bd / 2, 0, z0 + bt / 2), (bd - 2 * st, bw - 2 * st, bt), p["rho_maple"], color=wood),
    ]
    # inner slide members, on the box sides
    for side, sgn in (("l", 1), ("r", -1)):
        parts.append(box(f"slide_inner_{side}", (-bd / 2, sgn * (bw / 2 + p["slide_t"] / 6), z0 + bh / 2),
                         (p["slide_len"], p["slide_t"] / 3, p["slide_h"] * 0.7), mass=p["slide_member_kg"], color=steel))
    # the bar pull: a bar and two posts, centred on the front
    pz = fh / 2
    pd, so = p["pull_d"], p["pull_standoff"]
    mpost = 0.2 * p["pull_kg"] / 2
    parts += [
        box("pull_bar", (ft + so + pd / 2, 0, pz), (pd, p["pull_len"], pd), mass=0.8 * p["pull_kg"], color=steel),
        box("pull_post_l", (ft + so / 2, p["pull_cc"] / 2, pz), (so, pd, pd), mass=mpost, color=steel),
        box("pull_post_r", (ft + so / 2, -p["pull_cc"] / 2, pz), (so, pd, pd), mass=mpost, color=steel),
    ]
    return parts


def rail_parts(p, z_center):
    """The two intermediate slide members, in the rail link's frame (same origin as the cabinet face)."""
    steel = (0.66, 0.66, 0.68)
    y = p["opening_w"] / 2 - p["slide_t"] / 2
    return [
        box(f"slide_mid_{s}", (-p["slide_len"] / 2, sg * y, z_center), (p["slide_len"], p["slide_t"] / 3, p["slide_h"]),
            mass=p["slide_member_kg"], color=steel)
        for s, sg in (("l", 1), ("r", -1))
    ]


def cabinet_parts(p, drawer_z0):
    """The carcass, counter, door and fixed slide members, in the cabinet frame. The drawer cavity is left open."""
    carcass = (0.86, 0.78, 0.62)
    dark = (0.08, 0.08, 0.08)
    steel = (0.60, 0.60, 0.62)
    W, D, H, t = p["cab_w"], p["cab_d"], p["cab_h"], p["panel_t"]
    th = p["toe_h"]
    ow = p["opening_w"]
    deck_z = drawer_z0 - 0.012                                   # the deck under the drawer
    parts = [
        box("side_l", (-D / 2, (W - t) / 2, H / 2), (D, t, H), p["rho_carcass"], color=carcass),
        box("side_r", (-D / 2, -(W - t) / 2, H / 2), (D, t, H), p["rho_carcass"], color=carcass),
        box("back", (-D + t / 2, 0, (th + H) / 2), (t, W - 2 * t, H - th), p["rho_carcass"], color=carcass),
        box("floor", (-D / 2, 0, th + t / 2), (D - t, W - 2 * t, t), p["rho_carcass"], color=carcass),
        box("deck", (-D / 2, 0, deck_z - t / 2), (D - t, W - 2 * t, t), p["rho_carcass"], color=carcass),
        box("top_rail", (-0.05, 0, H - t / 2), (0.10, W - 2 * t, t), p["rho_carcass"], color=carcass),
        box("toe_kick", (-p["toe_setback"], 0, th / 2), (t, W, th), p["rho_carcass"], color=dark),
        box("counter", (-D / 2 + p["counter_overhang"] + p["front_t"] / 2, 0, H + p["counter_t"] / 2),
            (D + 2 * p["counter_overhang"] + p["front_t"], W + 0.04, p["counter_t"]), p["rho_counter"], color=dark),
    ]
    # the door (closed, part of the carcass link here: its hinge is not exercised in the clips)
    door_top = drawer_z0 + 0.0 - p["gap"]   # replaced below once the front's bottom is known
    parts.append(dict(name="_door_placeholder"))
    # outer slide members, screwed to the carcass sides (they fill the 12.7 mm gaps beside the opening)
    for s, sg in (("l", 1), ("r", -1)):
        parts.append(box(f"slide_outer_{s}", (-p["slide_len"] / 2 - 0.005, sg * (ow / 2 + p["slide_t"] / 3), drawer_z0 + p["box_h"] / 2 + 0.0),
                         (p["slide_len"], p["slide_t"] / 3, p["slide_h"] * 1.1), mass=p["slide_member_kg"], color=steel))
    del door_top
    return [q for q in parts if q.get("name") != "_door_placeholder"], deck_z


def mass_props(parts):
    """Total mass, centre of mass, and the inertia tensor about it, from axis-aligned solid boxes."""
    m = sum(q["m"] for q in parts)
    com = sum(q["m"] * q["c"] for q in parts) / m
    inertia = np.zeros((3, 3))
    for q in parts:
        a, b, c = q["s"]
        Ic = q["m"] / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
        d = q["c"] - com
        inertia += Ic + q["m"] * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return m, com, inertia


def principal(inertia):
    """Principal moments and the quaternion (w, x, y, z) of the principal axes."""
    vals, vecs = np.linalg.eigh(inertia)
    if np.linalg.det(vecs) < 0:
        vecs[:, 0] = -vecs[:, 0]
    q = Gf.Matrix3d(*vecs.T.flatten().tolist()).ExtractRotation().GetQuat()  # rows of the transpose = columns
    return vals, q


def add_body(stage, path, pos, parts, collide=True):
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    prim = xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    m, com, inertia = mass_props(parts)
    vals, q = principal(inertia)
    mapi = UsdPhysics.MassAPI.Apply(prim)
    mapi.CreateMassAttr(float(m))
    mapi.CreateCenterOfMassAttr(Gf.Vec3f(*com.tolist()))
    mapi.CreateDiagonalInertiaAttr(Gf.Vec3f(*vals.tolist()))
    mapi.CreatePrincipalAxesAttr(Gf.Quatf(q))
    for part in parts:
        cube = UsdGeom.Cube.Define(stage, f"{path}/{part['name']}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*part["c"].tolist()))
        cube.AddScaleOp().Set(Gf.Vec3f(*part["s"].tolist()))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*part["color"])])
        if collide:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        # each part's own mass is folded into the body's authored MassAPI; zero it here
        UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateDensityAttr(0.0)
    return dict(mass=m, com=com.tolist(), inertia=inertia.tolist(), principal=vals.tolist())


def prismatic(stage, path, body0, body1, pos0, lower, upper):
    j = UsdPhysics.PrismaticJoint.Define(stage, path)
    j.CreateBody0Rel().SetTargets([body0])
    j.CreateBody1Rel().SetTargets([body1])
    j.CreateAxisAttr("X")
    j.CreateLocalPos0Attr(Gf.Vec3f(*pos0))
    j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateLowerLimitAttr(float(lower))
    j.CreateUpperLimitAttr(float(upper))
    # The slides' end stops are steel on steel: a stiff MuJoCo limit (the importer's default, limit_ke=1e4 N/m,
    # let a hard pull overrun the stop by centimetres). 5 ms time constant, critically damped.
    j.GetPrim().CreateAttribute("mjc:solreflimit", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*LIMIT_SOLREF))
    j.GetPrim().CreateAttribute("mjc:solimplimit", Sdf.ValueTypeNames.FloatArray).Set([0.95, 0.99, 0.001, 0.5, 2.0])
    return j


def main(out: Path, overrides: dict | None = None) -> dict:
    p = dict(P)
    p.update(overrides or {})
    p["travel"] = p.get("travel_override", p["slide_len"])
    # the drawer front's bottom edge: the counter's underside less the reveal less the front's height
    front_z0 = p["cab_h"] - p["gap"] - p["front_h"]
    drawer_box_z0 = front_z0 + p["front_h"] - p["box_drop"] - p["box_h"]
    cab, deck_z = cabinet_parts(p, drawer_box_z0)
    # the door under the drawer: full width overlay, from the toe kick to the drawer front
    door_h = front_z0 - p["gap"] - p["toe_h"]
    cab.append(box("door", (p["front_t"] / 2, 0, p["toe_h"] + door_h / 2), (p["front_t"], p["front_w"], door_h),
                   p["rho_front"], color=(0.86, 0.78, 0.62)))
    cab.append(box("door_pull", (p["front_t"] + p["pull_standoff"] / 2, p["front_w"] / 2 - 0.05, p["toe_h"] + door_h - 0.12),
                   (p["pull_standoff"], p["pull_d"], p["pull_len"]), mass=p["pull_kg"], color=(0.72, 0.72, 0.74)))

    stage = Usd.Stage.CreateNew(str(out)) if not out.exists() else Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Cabinet")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

    report = {"params": p}
    report["cabinet"] = add_body(stage, "/Cabinet/cabinet", (0, 0, 0), cab)
    report["drawer"] = add_body(stage, "/Cabinet/drawer", (0.0, 0, front_z0), drawer_parts(p))
    rail_z = drawer_box_z0 + p["box_h"] / 2
    report["rail"] = add_body(stage, "/Cabinet/rail", (0.0, 0, 0), rail_parts(p, rail_z))

    jd = prismatic(stage, "/Cabinet/joints/drawer", "/Cabinet/cabinet", "/Cabinet/drawer", (0.0, 0.0, front_z0), 0.0, p["travel"])
    jr = prismatic(stage, "/Cabinet/joints/rail", "/Cabinet/cabinet", "/Cabinet/rail", (0.0, 0.0, 0.0), 0.0, p["travel"] / 2)
    # the rail follows the drawer: q_rail = 0 + 0.5 q_drawer
    jr.GetPrim().AddAppliedSchema("NewtonMimicAPI")
    jr.GetPrim().CreateRelationship("newton:mimicJoint").SetTargets([jd.GetPath()])
    jr.GetPrim().CreateAttribute("newton:mimicCoef0", Sdf.ValueTypeNames.Float).Set(0.0)
    jr.GetPrim().CreateAttribute("newton:mimicCoef1", Sdf.ValueTypeNames.Float).Set(0.5)

    # the drawer and rail touch nothing of their own cabinet: the slides carry them
    fp = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath("/Cabinet/drawer"))
    fp.CreateFilteredPairsRel().SetTargets(["/Cabinet/cabinet", "/Cabinet/rail"])
    fr = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath("/Cabinet/rail"))
    fr.CreateFilteredPairsRel().SetTargets(["/Cabinet/cabinet"])

    if out.exists():
        out.write_text(stage.GetRootLayer().ExportToString())
    else:
        stage.GetRootLayer().Save()
    report["front_z0"] = front_z0
    report["handle_point"] = [p["front_t"] + p["pull_standoff"] + p["pull_d"] / 2, 0.0, front_z0 + p["front_h"] / 2]
    return report


if __name__ == "__main__":
    out = HERE / "assets" / "drawer.usda"
    out.parent.mkdir(exist_ok=True)
    overrides = json.loads(sys.argv[1]) if len(sys.argv) > 1 else None
    rep = main(out, overrides)
    (HERE / "assets" / "drawer_massprops.json").write_text(json.dumps(rep, indent=1))
    for k in ("cabinet", "drawer", "rail"):
        print(f"{k:8s} mass {rep[k]['mass']:.3f} kg  com {np.round(rep[k]['com'], 4).tolist()}  I_principal {np.round(rep[k]['principal'], 4).tolist()}")
    print("travel", rep["params"]["travel"], "front bottom z", round(rep["front_z0"], 4), "handle", np.round(rep["handle_point"], 4).tolist())
