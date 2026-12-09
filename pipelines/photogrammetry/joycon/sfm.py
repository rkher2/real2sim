"""COLMAP camera reconstruction (Structure-from-Motion) with pycolmap, CPU only.
Usage: python3 sfm.py RAW_DIR IMAGES_DIR WORK_DIR
Puts each original resolution in its own subfolder so COLMAP fits a separate camera to each."""
import sys, os, glob, shutil, time
import pycolmap
from PIL import Image
from pillow_heif import register_heif_opener
register_heif_opener()

raw, images, work = sys.argv[1:4]
os.makedirs(work, exist_ok=True)
t0 = time.time()

# 1. group the converted JPEGs by original resolution (= camera mode)
groups = {}
for f in sorted(glob.glob(os.path.join(raw, '*.HEIC')) + glob.glob(os.path.join(raw, '*.heic'))):
    w, h = Image.open(f).size
    name = os.path.splitext(os.path.basename(f))[0] + '.jpg'
    groups.setdefault(f'cam_{max(w, h)}', []).append(name)
for cam, names in groups.items():
    os.makedirs(os.path.join(images, cam), exist_ok=True)
    for n in names:
        src = os.path.join(images, n)
        if os.path.exists(src):
            shutil.move(src, os.path.join(images, cam, n))
print({k: len(v) for k, v in groups.items()}, flush=True)

db = os.path.join(work, 'database.db')
if os.path.exists(db):
    os.remove(db)

# 2. features
ext = pycolmap.FeatureExtractionOptions()
ext.num_threads = 2
ext.sift.max_num_features = 3000   # ~1.7x this are stored (two orientations per point)
reader = pycolmap.ImageReaderOptions()
reader.camera_model = 'SIMPLE_RADIAL'
pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.PER_FOLDER,
                          reader_options=reader, extraction_options=ext)
print(f'features done: {time.time() - t0:.0f} s', flush=True)

# 3. matching (every pair)
mopt = pycolmap.FeatureMatchingOptions()
mopt.num_threads = 2
pycolmap.match_exhaustive(db, matching_options=mopt)
print(f'matching done: {time.time() - t0:.0f} s', flush=True)

# 4. incremental mapping
sparse = os.path.join(work, 'sparse')
os.makedirs(sparse, exist_ok=True)
recs = pycolmap.incremental_mapping(db, images, sparse)
print(f'mapping done: {time.time() - t0:.0f} s', flush=True)
total = sum(len(glob.glob(os.path.join(images, c, '*.jpg'))) for c in groups)
for i, r in recs.items():
    print(f'model {i}: {r.num_reg_images()} of {total} photos placed, {r.num_points3D()} 3D points, '
          f'mean reprojection error {r.compute_mean_reprojection_error():.2f} px', flush=True)
    for cid, cam in r.cameras.items():
        print(f'   camera {cid}: {cam.model.name} {cam.width}x{cam.height} params {cam.params.round(3).tolist()}')
