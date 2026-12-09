#!/usr/bin/env python3
"""
isaac_video.py - same scene as isaac_bench.py (25 envs, spheres thrown every 0.75 s, one tiled camera), but saves
every rendered frame as a 5x5 mosaic of all 25 camera tiles -> frames/<case>/frame_XXXX.png (then frames_to_mp4.py).
Not timed; separate from isaac_bench.py so benchmark runs are never affected by video options.

    isaaclab.sh -p benchmarks/isaac_video.py --usd-index usd/book_scan/index.json --case decomp:scan_5k_t512
"""
import argparse, json, math, os

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument('--usd-index', required=True); p.add_argument('--case', required=True)
p.add_argument('--num-envs', type=int, default=25); p.add_argument('--spacing', type=float, default=1.0)
p.add_argument('--n-spheres', type=int, default=5); p.add_argument('--frames', type=int, default=300)
p.add_argument('--cam-px', type=int, default=256); p.add_argument('--decimation', type=int, default=4)
p.add_argument('--out-dir', default='frames')
p.add_argument('--dump', action='store_true', help='print every prim of /World (env_0 only) with type, visibility, world bbox')
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args, headless=True, enable_cameras=True).app

import numpy as np, torch
from PIL import Image
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

ENTRY = json.load(open(args.usd_index))[args.case]
if isinstance(ENTRY, str):                  # variants index (benchmark cases): book_scan, defaults as in isaac_bench.py
    USD, SPAWN_Z, CAM_K = ENTRY, 0.1, 1.0
else:                                       # usd/objects/index.json from tools/object_to_usd.py
    USD, SPAWN_Z = ENTRY['usd'], ENTRY['spawn_z']
    CAM_K = min(1.4, max(0.5, ENTRY['size_m'] / 0.21))   # camera distance scaled to object size (book = 1.0)
R_SPH, M_SPH, PERIOD = 0.02, 0.05, 45


@configclass
class PeltSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path='/World/ground', spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path='/World/light', spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    obj = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Object', spawn=sim_utils.UsdFileCfg(usd_path=USD),
                         init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, SPAWN_Z)))


def look_at_xyzw(eye, target):
    d = [t - e for t, e in zip(target, eye)]
    yaw = math.atan2(d[1], d[0]); pitch = math.atan2(-d[2], math.hypot(d[0], d[1]))
    cz, sz, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return (-sz * sp, cz * sp, sz * cp, cz * cp)


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 240, device=args.device))
    cfg = PeltSceneCfg(num_envs=args.num_envs, env_spacing=args.spacing, replicate_physics=True)
    for s in range(args.n_spheres):
        setattr(cfg, f'sphere{s}', RigidObjectCfg(
            prim_path=f'{{ENV_REGEX_NS}}/Sphere{s}',
            spawn=sim_utils.SphereCfg(radius=R_SPH, rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                                      mass_props=sim_utils.MassPropertiesCfg(mass=M_SPH),
                                      collision_props=sim_utils.CollisionPropertiesCfg(),
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.3, 0.2))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.6 + 0.1 * s, 0.3))))
    eye = (0.45 * CAM_K, -0.45 * CAM_K, 0.4 * CAM_K)
    cfg.camera = CameraCfg(prim_path='{ENV_REGEX_NS}/Camera', width=args.cam_px, height=args.cam_px, data_types=['rgb'],
                           offset=CameraCfg.OffsetCfg(pos=eye, rot=look_at_xyzw(eye, (0.0, 0.0, 0.05 * CAM_K)), convention='world'),
                           spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.01, 20.0)))
    scene = InteractiveScene(cfg); sim.reset()
    if args.dump:
        import omni.usd
        from pxr import Usd, UsdGeom
        stage = omni.usd.get_context().get_stage()
        bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy', 'guide'])
        for pr in stage.Traverse():
            path = str(pr.GetPath())
            if '/env_' in path and '/env_0' not in path: continue
            vis = UsdGeom.Imageable(pr).ComputeVisibility() if pr.IsA(UsdGeom.Imageable) else '-'
            r = bbc.ComputeWorldBound(pr).ComputeAlignedRange() if pr.IsA(UsdGeom.Imageable) else None
            box = '' if r is None or r.IsEmpty() else f'min {tuple(round(v, 3) for v in r.GetMin())} max {tuple(round(v, 3) for v in r.GetMax())}'
            print(f'PRIM {path} [{pr.GetTypeName()}] vis={vis} {box}')
    spheres = [scene[f'sphere{s}'] for s in range(args.n_spheres)]
    gen = torch.Generator(device=scene.device); gen.manual_seed(0)
    n, dev, dt = scene.num_envs, scene.device, sim.get_physics_dt()
    side = int(math.ceil(math.sqrt(n)))
    out = os.path.join(args.out_dir, args.case.replace(':', '__')); os.makedirs(out, exist_ok=True)
    for k in range(args.frames):
        if k % PERIOD == 0:
            tgt = scene['obj'].data.root_pos_w.torch.clone()
            ident = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev).expand(n, 4)
            # Side-on throw: start 0.5 m out at the object's height, arrive horizontally after T = 0.2 s (2.5 m/s),
            # aimed at the object's origin (sphere centre >= R_SPH + 2 mm so it doesn't scrape the floor).
            # Differs from isaac_bench.py (top-down 0.25 s lob), which is kept as-is so benchmark numbers stay comparable.
            aim = tgt.clone(); aim[:, 2] = aim[:, 2].clamp(min=R_SPH + 0.002)
            T = 0.2
            for s in spheres:
                ang = torch.rand(n, device=dev, generator=gen) * 6.2832
                start = aim + torch.stack([0.5 * torch.cos(ang), 0.5 * torch.sin(ang), torch.zeros_like(ang)], 1)
                v = (aim - start) / T; v[:, 2] += 0.5 * 9.81 * T
                s.write_root_pose_to_sim_index(root_pose=torch.cat([start, ident], 1))
                s.write_root_velocity_to_sim_index(root_velocity=torch.cat([v, torch.zeros_like(v)], 1))
        for _ in range(args.decimation):
            scene.write_data_to_sim(); sim.step(render=False); scene.update(dt)
        sim.render()
        rgb = scene['camera'].data.output['rgb'].torch[..., :3].to(torch.uint8).cpu().numpy()   # (n, H, W, 3)
        H = W = args.cam_px; mosaic = np.zeros((side * H, side * W, 3), np.uint8)
        for i in range(n): r, c = divmod(i, side); mosaic[r * H:(r + 1) * H, c * W:(c + 1) * W] = rgb[i]
        Image.fromarray(mosaic).save(os.path.join(out, f'frame_{k:04d}.png'))
    print('wrote', args.frames, 'frames to', out)


if __name__ == '__main__':
    main(); app.close()
