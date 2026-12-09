#!/usr/bin/env python3
"""
decimate_meshlab.py - decimate each object's VISUAL mesh entirely with MeshLab (pymeshlab), keeping its texture.

  MeshLab filter: meshing_decimation_quadric_edge_collapse_with_texture (quadric edge collapse, Garland & Heckbert,
  with texture-coordinate-aware costs). The original UVs and texture image are kept - no re-unwrap, no re-bake.
  Collision geoms, mass and inertia are untouched (only the visual mesh changes).
  Error check: MeshLab's Hausdorff distance (decimated -> original, sampled), reported in mm.

    python tools/decimate_meshlab.py objects/book_scan objects/football objects/pencil objects/joycon_v3 \
        --faces 5000 --out decimated_meshlab5k

Writes OUT/<object dir name>/visual.obj (+ copy of the texture) and OUT/manifest.json.
Needs pymeshlab (pip). Runs on CPU.
"""
import argparse, json, os, shutil, xml.etree.ElementTree as ET
import pymeshlab


def visual_mesh(obj_dir):
    xml = next(os.path.join(obj_dir, f) for f in sorted(os.listdir(obj_dir)) if f.endswith('.xml') and f != 'scene.xml')
    r = ET.parse(xml).getroot()
    meshes = {m.get('name'): m.get('file') for m in r.iter('mesh')}
    tex = {t.get('name'): t.get('file') for t in r.iter('texture')}
    mats = {m.get('name'): tex.get(m.get('texture')) for m in r.iter('material')}
    g = next(g for g in r.iter('geom') if g.get('contype') == '0' and g.get('conaffinity') == '0')
    t = mats.get(g.get('material'))
    return os.path.join(obj_dir, meshes[g.get('mesh')]), (os.path.join(obj_dir, t) if t else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('objects', nargs='+'); ap.add_argument('--faces', type=int, default=5000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from importlib.metadata import version
    man = {'tool': f"pymeshlab {version('pymeshlab')}", 'filter': 'meshing_decimation_quadric_edge_collapse_with_texture',
           'target_faces': a.faces, 'objects': {}}
    for o in a.objects:
        name = os.path.basename(os.path.normpath(o))
        src, tex = visual_mesh(o)
        d = os.path.join(a.out, name); os.makedirs(d, exist_ok=True)
        ms = pymeshlab.MeshSet()
        ms.load_new_mesh(os.path.abspath(src))      # mesh 0: original, kept untouched for the error check
        ms.load_new_mesh(os.path.abspath(src))      # mesh 1: current, decimated in place
        n0 = ms.current_mesh().face_number()
        ms.meshing_remove_duplicate_vertices()
        if ms.current_mesh().face_number() > a.faces:
            ms.meshing_decimation_quadric_edge_collapse_with_texture(
                targetfacenum=a.faces, qualitythr=0.3, extratcoordw=1.0, preserveboundary=True, boundaryweight=1.0,
                optimalplacement=True, preservenormal=True, planarquadric=True)
        n1 = ms.current_mesh().face_number()
        out = os.path.join(d, 'visual.obj')
        ms.save_current_mesh(os.path.abspath(out), save_wedge_texcoord=True, save_vertex_normal=False,
                             save_vertex_color=False, save_textures=False)
        if tex: shutil.copy(tex, os.path.join(d, os.path.basename(tex)))
        # Hausdorff distance, decimated (mesh 1) -> original (mesh 0), sampled on the decimated surface
        diag = ms.mesh(0).bounding_box().diagonal()
        h = ms.get_hausdorff_distance(sampledmesh=1, targetmesh=0, samplevert=True, sampleface=True, samplenum=200000)
        r = dict(source=src, faces_before=n0, faces_after=n1, texture=tex, visual=out,
                 hausdorff_max_mm=round(h['max'] * 1000, 3), hausdorff_mean_mm=round(h['mean'] * 1000, 3),
                 hausdorff_rms_mm=round(h['RMS'] * 1000, 3), bbox_diag_mm=round(diag * 1000, 1))
        man['objects'][name] = r
        print(f"{name}: {n0} -> {n1} faces; Hausdorff max {r['hausdorff_max_mm']} mm, mean {r['hausdorff_mean_mm']} mm "
              f"(object diag {r['bbox_diag_mm']} mm)")
    json.dump(man, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
