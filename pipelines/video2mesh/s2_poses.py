"""Stage 2: COLMAP poses on UNMASKED frames (pycolmap, CPU), then undistort -> OUT/data (2DGS layout).
python s2_poses.py CLIP_DIR [--threads N]   (CLIP_DIR has frames/ from s1). Writes CLIP_DIR/colmap/, CLIP_DIR/data/, poses.json"""
import argparse, glob, json, os, shutil, sys, time
import pycolmap
ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--threads", type=int, default=os.cpu_count())
a = ap.parse_args()
frames, work, data = (os.path.join(a.clip, d) for d in ("frames", "colmap", "data"))
if os.path.exists(os.path.join(a.clip, "poses.json")):
    (print("skip: poses.json exists"), sys.exit(0))
os.makedirs(work, exist_ok=True); db = os.path.join(work, "database.db")
if os.path.exists(db): os.remove(db)
t0 = time.time(); T = {}
ext = pycolmap.FeatureExtractionOptions(); ext.num_threads = a.threads; ext.sift.max_num_features = 3000
rd = pycolmap.ImageReaderOptions(); rd.camera_model = "OPENCV"
pycolmap.extract_features(db, frames, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=rd, extraction_options=ext)
T["features_s"] = round(time.time() - t0)
mo = pycolmap.FeatureMatchingOptions(); mo.num_threads = a.threads
pycolmap.match_exhaustive(db, matching_options=mo)
T["matching_s"] = round(time.time() - t0 - T["features_s"])
sparse = os.path.join(work, "sparse"); shutil.rmtree(sparse, ignore_errors=True); os.makedirs(sparse)
recs = pycolmap.incremental_mapping(db, frames, sparse)
T["mapping_s"] = round(time.time() - t0 - T["features_s"] - T["matching_s"])
n = len(glob.glob(f"{frames}/*.jpg"))
models = {int(i): {"registered": r.num_reg_images(), "points": r.num_points3D(),
                   "reproj_px": round(r.compute_mean_reprojection_error(), 3)} for i, r in recs.items()}
best = max(recs, key=lambda i: recs[i].num_reg_images()); r = recs[best]
reg = sorted(int(im.name[:5]) for im in r.images.values())
missing = sorted(set(range(n)) - set(reg))
# contiguous ranges of unregistered frames
rng, s = [], None
for k in missing:
    if s is None or k != rng[-1][1] + 1: rng.append([k, k])
    else: rng[-1][1] = k
shutil.rmtree(data, ignore_errors=True)
pycolmap.undistort_images(data, os.path.join(sparse, str(best)), frames, output_type="COLMAP")
os.makedirs(f"{data}/sparse/0", exist_ok=True)
for f in glob.glob(f"{data}/sparse/*.bin"): shutil.move(f, f"{data}/sparse/0/")
T["total_s"] = round(time.time() - t0)
out = {"frames": n, "models": models, "best_model": int(best), "registered_pct": round(100 * len(reg) / n, 1),
       "unregistered_ranges": rng, "camera": str(next(iter(r.cameras.values()))), "time": T,
       "checks": {"one_model": len(recs) == 1, "reg_ge_95": len(reg) >= 0.95 * n,
                  "reproj_lt_1_5": models[int(best)]["reproj_px"] < 1.5}}
json.dump(out, open(os.path.join(a.clip, "poses.json"), "w"), indent=1); print(json.dumps(out, indent=1))
