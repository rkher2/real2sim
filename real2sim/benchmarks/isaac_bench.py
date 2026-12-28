#!/usr/bin/env python3
"""
isaac_bench.py - Isaac Lab throughput: scanned vs primitive object, 25 envs (5x5), pelted with spheres,
optionally rendered by one tiled camera (one tile per env) instead of a video recorder.

Target: Isaac Lab v3.0.0-EA (built for Isaac Sim 6.1), PhysX backend (the default PhysicsCfg).
    # physics only (no rendering cost at all):
    isaaclab.sh -p benchmarks/isaac_bench.py --usd-index usd/book_scan/index.json --case box:box_plain
    # with the tiled camera:
    isaaclab.sh -p benchmarks/isaac_bench.py --usd-index usd/book_scan/index.json --case box:box_plain --camera

Each case = one USD from variants_to_usd.py (collision:visual). Kit cannot be restarted in-process, so the script runs
ONE case per process; slurm/isaac_bench.sbatch loops over the cases.

v3.0.0-EA API notes (vs the Isaac Lab 2.x draft this replaced):
  - --headless / --enable_cameras are no longer CLI flags; passed as AppLauncher kwargs here (always headless).
  - TiledCamera is a deprecated alias: Camera/CameraCfg now do the vectorised (tiled) rendering themselves.
  - quaternions are (x, y, z, w);  write_root_*_to_sim(data) -> write_root_*_to_sim_index(root_pose=..., env_ids=...)
  - asset/sensor .data.* return ProxyArray -> use .torch
"""
import argparse, json, math, os, time

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument('--usd-index', required=True); p.add_argument('--case', required=True, help='col:vis key from index.json')
p.add_argument('--num-envs', type=int, default=25); p.add_argument('--spacing', type=float, default=1.0)
p.add_argument('--n-spheres', type=int, default=5); p.add_argument('--steps', type=int, default=1200)
p.add_argument('--warmup', type=int, default=120); p.add_argument('--camera', action='store_true')
p.add_argument('--cam-px', type=int, default=128); p.add_argument('--decimation', type=int, default=4)
p.add_argument('--run', type=int, default=0, help='repeat index (for run-to-run spread)')
p.add_argument('--out', default='results_isaac.jsonl')
AppLauncher.add_app_launcher_args(p)          # --device, --experience, --visualizer, --kit_args ...
args = p.parse_args()
app = AppLauncher(args, headless=True, enable_cameras=args.camera).app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass

USD = json.load(open(args.usd_index))[args.case]
R_SPH, M_SPH = 0.02, 0.05
PERIOD = 45                                   # env steps between throws: 45 / 60 Hz = 0.75 s


@configclass
class PeltSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path='/World/ground', spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path='/World/light', spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    obj = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Object',
                         spawn=sim_utils.UsdFileCfg(usd_path=USD),
                         init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.1)))


def add_spheres(cfg, n):
    for s in range(n):
        setattr(cfg, f'sphere{s}', RigidObjectCfg(
            prim_path=f'{{ENV_REGEX_NS}}/Sphere{s}',
            spawn=sim_utils.SphereCfg(radius=R_SPH, rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                                      mass_props=sim_utils.MassPropertiesCfg(mass=M_SPH),
                                      collision_props=sim_utils.CollisionPropertiesCfg(),
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.3, 0.2))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.6 + 0.1 * s, 0.3))))


def look_at_xyzw(eye, target):
    """Quaternion (x, y, z, w) for the 'world' camera convention (forward +X, up +Z) looking from eye to target."""
    d = [t - e for t, e in zip(target, eye)]
    yaw = math.atan2(d[1], d[0]); pitch = math.atan2(-d[2], math.hypot(d[0], d[1]))   # +pitch about Y tilts +X down
    cz, sz, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return (-sz * sp, cz * sp, sz * cp, cz * cp)                                        # qz(yaw) * qy(pitch)


def add_camera(cfg, px):
    from isaaclab.sensors import CameraCfg
    eye = (0.45, -0.45, 0.4)
    cfg.camera = CameraCfg(
        prim_path='{ENV_REGEX_NS}/Camera', width=px, height=px, data_types=['rgb'],
        offset=CameraCfg.OffsetCfg(pos=eye, rot=look_at_xyzw(eye, (0.0, 0.0, 0.05)), convention='world'),
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.01, 20.0)))


def launch(scene, spheres, gen):
    """Throw every sphere at its env's object from a random direction (0.25 s ballistic flight)."""
    n = scene.num_envs; dev = scene.device; g = 9.81; tf = 0.25
    tgt = scene['obj'].data.root_pos_w.torch.clone()
    ident = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev).expand(n, 4)                 # (x, y, z, w)
    for s in spheres:
        ang = torch.rand(n, device=dev, generator=gen) * 6.2832
        start = tgt + torch.stack([0.5 * torch.cos(ang), 0.5 * torch.sin(ang), torch.full_like(ang, 0.15)], 1)
        v = (tgt - start) / tf; v[:, 2] += 0.5 * g * tf
        s.write_root_pose_to_sim_index(root_pose=torch.cat([start, ident], 1))
        s.write_root_velocity_to_sim_index(root_velocity=torch.cat([v, torch.zeros_like(v)], 1))


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 240, device=args.device))
    cfg = PeltSceneCfg(num_envs=args.num_envs, env_spacing=args.spacing, replicate_physics=True)
    add_spheres(cfg, args.n_spheres)
    if args.camera: add_camera(cfg, args.cam_px)
    scene = InteractiveScene(cfg)
    sim.reset()
    spheres = [scene[f'sphere{s}'] for s in range(args.n_spheres)]
    gen = torch.Generator(device=scene.device); gen.manual_seed(0)
    dt_phys = sim.get_physics_dt()

    def env_step(k):
        if k % PERIOD == 0: launch(scene, spheres, gen)
        for _ in range(args.decimation):
            scene.write_data_to_sim(); sim.step(render=False); scene.update(dt_phys)
        if args.camera:
            sim.render(); _ = scene['camera'].data.output['rgb'].torch

    for k in range(args.warmup): env_step(k)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
    for k in range(args.steps): env_step(k)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0

    # sanity: did the object get hit / move at all?  (guards against the "object doesn't move" failure)
    obj_pos = scene['obj'].data.root_pos_w.torch
    res = dict(case=args.case, run=args.run, usd=USD, envs=scene.num_envs, steps=args.steps,
               camera=args.camera, cam_px=args.cam_px if args.camera else 0,
               env_steps_per_s=scene.num_envs * args.steps / dt, steps_per_s=args.steps / dt,
               realtime_factor=args.steps * args.decimation * dt_phys / dt,
               obj_xy_disp_mean_m=float((obj_pos[:, :2] - scene.env_origins[:, :2]).norm(dim=1).mean()),
               gpu=torch.cuda.get_device_name(),
               # whole-device used memory (PhysX + RTX + torch); torch's own allocator reports ~0 here
               gpu_used_gb=(lambda f_t: (f_t[1] - f_t[0]) / 1e9)(torch.cuda.mem_get_info()))
    if args.camera:
        import numpy as np
        from PIL import Image
        img = scene['camera'].data.output['rgb'].torch[0].cpu().numpy()
        os.makedirs('bench_frames', exist_ok=True)
        Image.fromarray(img[..., :3].astype(np.uint8)).save(f"bench_frames/{args.case.replace(':', '__')}.png")
    print('RESULT ' + json.dumps(res)); open(args.out, 'a').write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main(); app.close()
