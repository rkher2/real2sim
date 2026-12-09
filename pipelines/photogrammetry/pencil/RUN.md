# Pencil scan pipeline (COLMAP + OpenMVS, CPU only)
Run from a work dir that has raw/ (HEIC photos). Needs: pycolmap, OpenMVS 2.4 (conda-forge `openmvs`), trimesh, scipy, pillow-heif, triangle.
1. python3 convert.py                 # HEIC -> images/ (1600 px)           ~2 min
2. python3 sfm.py                     # SIFT + exhaustive match + mapping   ~1 h on 2 CPUs
3. python3 roi_masks.py               # undistort -> dense/, capsule masks
4. cd dense; InterfaceCOLMAP -i . -o scene.mvs --image-folder images
   DensifyPointCloud scene.mvs -o scene_dense.mvs --resolution-level 0 --ignore-mask-label 0   # ~70 min / 2 CPUs
   ReconstructMesh scene_dense.mvs -o scene_mesh.ply
5. python3 clean_on_table.py ; python3 loft.py   # -> dense/pencil_solid.ply (watertight)
6. MOVE the *.mask.png files out of images/ first, then:
   TextureMesh scene_dense.mvs -m pencil_solid.ply -o pencil_tex2.mvs --export-type obj --close-holes 0 \
     --empty-color 15119400 --global-seam-leveling 0 --local-seam-leveling 0
   (seam leveling ON blacks out the texture with this mesh)
7. python3 export_pencil.py dense/pencil_tex2.obj dense/roi.json dense/pencil_clean.ply.plane.json export
   python3 scan_to_sim.py export/pencil.obj --mass-g 6 --longest-cm 17.08 --name pencil --out objects/pencil
On Oscar: steps 2 and 4 are the slow ones; with 16-32 CPUs they drop to minutes. COLMAP-CUDA / OpenMVS-CUDA on a GPU node cut them further.
