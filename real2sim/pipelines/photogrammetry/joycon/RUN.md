# Joy-Con scan pipeline (COLMAP + OpenMVS, CPU). Photos face-up on a surface.
1. MAX_PX=2400 python3 convert.py raw images sheet.jpg          # HEIC -> JPEG; drop photos where the object looks different (e.g. pre-powder)
2. python3 sfm.py raw images work                               # ~45 min on 2 CPUs (266 photos)
3. python3 roi_box.py work/sparse/0 images dense                # finds the object (blue points), undistorts, writes masks
4. cd dense; InterfaceCOLMAP -i . -o scene.mvs --image-folder images
   DensifyPointCloud scene.mvs -o scene_dense.mvs --resolution-level 0 --max-resolution 1600 --ignore-mask-label 0   # ~3 h on 2 CPUs
   (its fusion step needs >7 GB RAM here; if it is killed, the depth maps are already on disk:)
   python3 fuse_dmaps.py dense dense/roi.json dense/fused.ply   # low-memory fusion, ~3 min
5. python3 joycon_solid.py dense/fused.ply dense/roi.json model --cell 0.008   # watertight solid, back at spec thickness
6. move dense/images/**/*.mask.png out, then
   TextureMesh scene.mvs -m joycon_solid_world.ply -o joycon_tex.mvs --export-type obj --close-holes 0 --global-seam-leveling 0 --local-seam-leveling 0
7. python3 export_joycon.py dense/joycon_tex.obj model/frame.json export
   python3 scan_to_sim.py export/joycon.obj --mass-g 49 --longest-cm 10.2 --name joycon --out objects/joycon --pose 1
Colour thresholds in roi_box.py / joycon_solid.py assume a blue Joy-Con on a beige surface; edit the HSV ranges for other colours.
On Oscar (16-32 cores, more RAM): step 4 drops to well under an hour and DensifyPointCloud's own fusion works; you can also use --max-resolution 2400+.

## v2 clean-up (smoother surface, clean texture)
5'. python3 joycon_solid.py dense/fused.ply dense/roi.json model2 --cell 0.008 --carve dense --flat-mm 0.8
    --carve: trims the outline where near-overhead photos see blanket (width check stays independent of the spec)
    --flat-mm: snaps the blue shell to its plane within +-0.8 mm; black controls (stick, buttons) keep scanned shape;
               rim gets one consistent rounded profile; Taubin smoothing removes wall stair-steps
6'. TextureMesh as in step 6 on model2/joycon_solid_world.ply, then
    python3 clean_texture.py dense/joycon_tex2.obj model2/frame.json clean_atlas.jpg  (copy over the atlas jpg)
    shell = clean blue measured from the pre-powder photos; rail = black; controls = photo texture
7'. export_joycon.py ... export2 ; scan_to_sim.py export2/joycon.obj ... --pose 0 (check the pose list: pick the 2.0 cm tall, back-down one)

## v3: scan-fitted smooth model
python3 fit_joycon.py model2 export3      # needs model2/ from the v2 step (topf.npy, grid.json, frame.json)
python3 scan_to_sim.py export3/joycon.obj --mass-g 49 --longest-cm 10.16 --name joycon --out objects/joycon_v3 --pose <the 1.9 cm tall one>
Measured from the scan: outline (rounded rectangle: length, mean width, 4 corner radii), top-edge profile, stick and button
positions/diameters/heights. From spec/assumed: 13.9 mm thickness, back-edge rounding = front. Parameters saved to fit_params.json.
