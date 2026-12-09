#!/usr/bin/env python3
"""
isaac_drawer_bench.py - many articulated drawers at once: each drawer is driven open and shut while balls rain into it.

Target: Isaac Lab 2.3.2 / Isaac Sim 5.1 (slurm/isaaclab232_env.sh), PhysX GPU pipeline.
One asset per process (Kit cannot restart in-process); slurm/isaac_drawer_bench.sbatch loops over cases.

    isaaclab.sh -p benchmarks/isaac_drawer_bench.py --asset real_hi --num-envs 1024 --out results/drawer.jsonl
    isaaclab.sh -p benchmarks/isaac_drawer_bench.py --asset sektion --num-envs 1024 --camera --out ...

Per env: one cabinet (root fixed to the world), its drawer driven by a joint position target that sweeps
5 % -> 95 % of travel and back (raised cosine, --period s, random phase per env), and --n-balls balls (regulation
baseball: r 36.9 mm, 145 g, restitution 0.55 with 'max' combine so they really bounce) dropped from 0.35 m above
the drawer, each re-dropped every --redrop s (staggered). Balls left in the drawer get carried and squeezed when
it shuts: a stability test as well as a load.

Reports (one JSON line): env-steps/s, real-time factor, scene build time, GPU memory, and physical sanity:
drawer tracking RMS (fraction of travel), worst joint-limit overrun, mimic error (rail vs half the drawer,
our asset only), balls below the floor (tunnelled), balls flung > 20 m/s, NaNs.
"""
import argparse, json, math, os, time

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument('--asset', required=True, help='boxes | real_hi | real_lo (articulated/drawer/usd) | sektion | any .usd path')
p.add_argument('--num-envs', type=int, default=1024); p.add_argument('--spacing', type=float, default=2.5)
p.add_argument('--n-balls', type=int, default=4); p.add_argument('--ball-usd', default=None,
               help='USD of a ball (rigid body + collider), e.g. the scanned baseball; default = sphere primitive')
p.add_argument('--steps', type=int, default=600); p.add_argument('--warmup', type=int, default=120)
p.add_argument('--dt', type=float, default=1 / 240); p.add_argument('--decimation', type=int, default=4)
p.add_argument('--period', type=float, default=4.0, help='open-shut cycle, s')
p.add_argument('--redrop', type=float, default=2.0, help='each ball is re-dropped this often, s')
p.add_argument('--camera', action='store_true'); p.add_argument('--cam-px', type=int, default=64)
p.add_argument('--save-frames', type=int, default=0, help='also dump this many tiled frames (env 0..15 mosaic) as PNG')
p.add_argument('--run', type=int, default=0); p.add_argument('--out', default='results/isaac_drawer.jsonl')
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.headless = True
if args.camera: args.enable_cameras = True
app = AppLauncher(args).app

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

HERE = os.path.dirname(os.path.abspath(__file__))
DRAWER_USD = os.path.join(HERE, '..', 'articulated', 'drawer', 'usd')
R_BALL, M_BALL = 0.0369, 0.1455                      # regulation baseball (spec, unchecked)

# asset table: usd, the driven joint, the drawer body, joints held shut, spawn height
ASSETS = {
    'sektion': dict(usd=f'{ISAAC_NUCLEUS_DIR}/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd',
                    joint='drawer_top_joint', body='drawer_top', hold=['drawer_bottom_joint', 'door_left_joint', 'door_right_joint'],
                    pos=(0.0, 0.0, 0.4)),
}
for v in ('boxes', 'real_hi', 'real_lo'):
    ASSETS[v] = dict(usd=os.path.abspath(os.path.join(DRAWER_USD, f'drawer_{v}.usda')), joint='drawer', body='drawer',
                     hold=[], pos=(0.0, 0.0, 0.0), mimic=('rail', 0.5))
A = ASSETS.get(args.asset) or dict(usd=args.asset, joint='.*drawer.*', body='.*drawer.*', hold=[], pos=(0, 0, 0))


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path='/World/ground', spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path='/World/light', spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    cabinet = ArticulationCfg(
        prim_path='{ENV_REGEX_NS}/Cabinet',
        spawn=sim_utils.UsdFileCfg(usd_path=A['usd'], activate_contact_sensors=False,
                                   articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True)),
        init_state=ArticulationCfg.InitialStateCfg(pos=A['pos']),
        # gains are placeholders: set from the drawer's own mass after reset (same closed-loop bandwidth for every asset)
        actuators={'drive': ImplicitActuatorCfg(joint_names_expr=[A['joint']], stiffness=1000.0, damping=100.0,
                                                effort_limit_sim=400.0)}
        | ({'hold': ImplicitActuatorCfg(joint_names_expr=A['hold'], stiffness=50.0, damping=5.0)} if A['hold'] else {}),
    )


def ball_cfg(i):
    mat = sim_utils.RigidBodyMaterialCfg(static_friction=0.5, dynamic_friction=0.4, restitution=0.55,
                                         restitution_combine_mode='max')
    if args.ball_usd:
        spawn = sim_utils.UsdFileCfg(usd_path=args.ball_usd)
    else:
        spawn = sim_utils.SphereCfg(radius=R_BALL, rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                                    mass_props=sim_utils.MassPropertiesCfg(mass=M_BALL),
                                    collision_props=sim_utils.CollisionPropertiesCfg(), physics_material=mat,
                                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.93, 0.88)))
    return RigidObjectCfg(prim_path=f'{{ENV_REGEX_NS}}/Ball{i}', spawn=spawn,
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, 0.15 * i - 0.2, 1.5 + 0.1 * i)))


def look_at_wxyz(eye, target):
    d = [t - e for t, e in zip(target, eye)]
    yaw = math.atan2(d[1], d[0]); pitch = math.atan2(-d[2], math.hypot(d[0], d[1]))
    cz, sz, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return (cz * cp, -sz * sp, cz * sp, sz * cp)


def main():
    t_build = time.perf_counter()
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=args.dt, device=args.device))
    cfg = SceneCfg(num_envs=args.num_envs, env_spacing=args.spacing, replicate_physics=True)
    for i in range(args.n_balls): setattr(cfg, f'ball{i}', ball_cfg(i))
    if args.camera:
        from isaaclab.sensors import TiledCameraCfg
        eye = (1.7, -1.1, 1.5)
        cfg.camera = TiledCameraCfg(prim_path='{ENV_REGEX_NS}/Camera', width=args.cam_px, height=args.cam_px, data_types=['rgb'],
                                    offset=TiledCameraCfg.OffsetCfg(pos=eye, rot=look_at_wxyz(eye, (0.1, 0.0, 0.6)), convention='world'),
                                    spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, clipping_range=(0.01, 20.0)))
    scene = InteractiveScene(cfg)
    sim.reset()
    t_build = time.perf_counter() - t_build
    cab = scene['cabinet']; balls = [scene[f'ball{i}'] for i in range(args.n_balls)]
    n, dev = scene.num_envs, scene.device
    jd = cab.find_joints(A['joint'])[0][0]; bd = cab.find_bodies(A['body'])[0][0]
    lim = (cab.data.joint_pos_limits if hasattr(cab.data, 'joint_pos_limits') else cab.data.joint_limits)[0, jd]
    lo, hi = float(lim[0]), float(lim[1]); travel = hi - lo
    # same closed-loop bandwidth for every asset: 3 Hz, damping ratio 0.7, on the drawer's own mass (+ mimic rail)
    m = float(cab.data.default_mass[0, bd]); mim = None
    if A.get('mimic'):
        rb = cab.find_bodies(A['mimic'][0])[0][0]; rj = cab.find_joints(A['mimic'][0])[0][0]
        m += float(cab.data.default_mass[0, rb]) * A['mimic'][1] ** 2; mim = (rj, A['mimic'][1])
    w = 2 * math.pi * 3.0; kp, kd = m * w * w, 2 * 0.7 * m * w
    cab.write_joint_stiffness_to_sim(torch.full((n, 1), kp, device=dev), joint_ids=[jd])
    cab.write_joint_damping_to_sim(torch.full((n, 1), kd, device=dev), joint_ids=[jd])

    gen = torch.Generator(device=dev); gen.manual_seed(args.run)
    phase = torch.rand(n, device=dev, generator=gen) * args.period
    dt_env = args.dt * args.decimation
    redrop_k = max(1, round(args.redrop / dt_env))
    ident = torch.tensor([1.0, 0, 0, 0], device=dev).expand(n, 4)

    def drawer_drop_point():
        d = cab.data
        P = d.body_com_pos_w[:, bd] if hasattr(d, 'body_com_pos_w') else d.body_pos_w[:, bd]
        return P

    def drop(i):
        c = drawer_drop_point()
        off = (torch.rand(n, 3, device=dev, generator=gen) - 0.5) * torch.tensor([0.25, 0.25, 0.0], device=dev)
        pos = c + off + torch.tensor([0, 0, 0.35], device=dev)
        vel = torch.zeros(n, 6, device=dev); vel[:, :2] = (torch.rand(n, 2, device=dev, generator=gen) - 0.5) * 0.6
        balls[i].write_root_pose_to_sim(torch.cat([pos, ident], 1)); balls[i].write_root_velocity_to_sim(vel)

    stats = dict(track_sq=torch.zeros((), device=dev), track_n=0, overrun=torch.zeros((), device=dev),
                 mimic=torch.zeros((), device=dev), tunnel=torch.zeros((), device=dev), fling=torch.zeros((), device=dev))
    tgt = torch.zeros(n, 1, device=dev)

    def env_step(k, measure):
        t = k * dt_env
        if k % redrop_k in [round(i * redrop_k / max(1, args.n_balls)) for i in range(args.n_balls)]:
            for i in range(args.n_balls):
                if k % redrop_k == round(i * redrop_k / max(1, args.n_balls)): drop(i)
        frac = 0.05 + 0.9 * (0.5 - 0.5 * torch.cos(2 * math.pi * (t + phase) / args.period))
        tgt[:, 0] = lo + frac * travel
        cab.set_joint_position_target(tgt, joint_ids=[jd])
        for _ in range(args.decimation):
            scene.write_data_to_sim(); sim.step(render=False); scene.update(args.dt)
        if args.camera:
            sim.render(); _ = scene['camera'].data.output['rgb']
        if measure:
            q = cab.data.joint_pos
            stats['track_sq'] += ((q[:, jd] - tgt[:, 0]) / travel).pow(2).mean(); stats['track_n'] += 1
            L = cab.data.joint_pos_limits if hasattr(cab.data, 'joint_pos_limits') else cab.data.joint_limits
            stats['overrun'] = torch.maximum(stats['overrun'], torch.maximum(q - L[..., 1], L[..., 0] - q).max())
            if mim: stats['mimic'] = torch.maximum(stats['mimic'], (q[:, mim[0]] - mim[1] * q[:, jd]).abs().max())
            for b in balls:
                stats['tunnel'] += (b.data.root_pos_w[:, 2] < -0.02).sum()
                stats['fling'] += (b.data.root_lin_vel_w.norm(dim=1) > 20).sum()

    for k in range(args.warmup): env_step(k, False)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for k in range(args.warmup, args.warmup + args.steps): env_step(k, False)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    # physical checks in a separate (untimed) pass so the reads don't perturb the timing
    for k in range(args.warmup + args.steps, args.warmup + args.steps + 240): env_step(k, True)

    states = [cab.data.joint_pos, cab.data.joint_vel] + [b.data.root_state_w for b in balls]
    res = dict(asset=args.asset, usd=A['usd'], run=args.run, envs=n, n_balls=args.n_balls, ball_usd=args.ball_usd,
               steps=args.steps, dt=args.dt, decimation=args.decimation, camera=args.camera,
               cam_px=args.cam_px if args.camera else 0,
               env_steps_per_s=n * args.steps / dt, steps_per_s=args.steps / dt,
               realtime_factor=args.steps * dt_env / dt, build_s=t_build,
               drawer_mass_kg=m, kp=kp, kd=kd, travel_m=travel,
               track_rms_frac=float((stats['track_sq'] / max(1, stats['track_n'])).sqrt()),
               max_limit_overrun_m=float(stats['overrun']), mimic_err_max_m=float(stats['mimic']) if mim else None,
               ball_below_floor_events=int(stats['tunnel']), ball_fling_events=int(stats['fling']),
               nan=bool(any(torch.isnan(s).any() for s in states)),
               gpu=torch.cuda.get_device_name(), gpu_used_gb=(lambda f_t: (f_t[1] - f_t[0]) / 1e9)(torch.cuda.mem_get_info()))
    if args.camera and args.save_frames:
        import numpy as np
        from PIL import Image
        os.makedirs('bench_frames/drawer', exist_ok=True)
        for f in range(args.save_frames):
            env_step(args.warmup + args.steps + 240 + f, False)
            img = scene['camera'].data.output['rgb'][:16].cpu().numpy()[..., :3].astype(np.uint8)
            s = args.cam_px; mos = img.reshape(4, 4, s, s, 3).transpose(0, 2, 1, 3, 4).reshape(4 * s, 4 * s, 3)
            Image.fromarray(mos).save(f'bench_frames/drawer/{args.asset}_{f:03d}.png')
    print('RESULT ' + json.dumps(res)); open(args.out, 'a').write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
    # Kit's shutdown (app.close) can hang for the whole job after the results are written (seen on Isaac Sim 5.1):
    # results are already flushed, so leave hard.
    import sys; sys.stdout.flush(); os._exit(0)
