"""Object reset for the lift tasks: a random start position kept away from the gripper, plus a random yaw.

Isaac Lab's stock reset (mdp.reset_root_state_uniform) samples x/y offsets around the default position and
applies orientation offsets in the object's own frame. This one instead:
  - samples x, y uniformly in a box (env frame: the robot base is at the env origin, x forward, z up)
  - redraws any sample closer than min_gripper_dist (horizontal) to the gripper's start position, or farther
    than max_base_dist from the robot base (so the object stays reachable)
  - rotates the object about the world vertical by a random yaw, composed in the world frame, so an object
    whose default orientation is rotated (the book standing on its spine) stays upright
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul


def reset_object_away_from_gripper(
    env,
    env_ids: torch.Tensor,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    gripper_xy: tuple[float, float],
    min_gripper_dist: float,
    max_base_dist: float,
    yaw_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    asset = env.scene[asset_cfg.name]
    n, dev = len(env_ids), env.device
    lo = torch.tensor([x_range[0], y_range[0]], device=dev)
    hi = torch.tensor([x_range[1], y_range[1]], device=dev)
    g = torch.tensor(gripper_xy, device=dev)

    def ok(p):
        return (torch.linalg.norm(p - g, dim=1) >= min_gripper_dist) & (torch.linalg.norm(p, dim=1) <= max_base_dist)

    xy = lo + (hi - lo) * torch.rand(n, 2, device=dev)
    for _ in range(50):   # rejection sampling; the allowed area is most of the box, so this ends in a few rounds
        bad = ~ok(xy)
        if not bad.any():
            break
        xy[bad] = lo + (hi - lo) * torch.rand(int(bad.sum()), 2, device=dev)
    # anything still invalid after 50 rounds (vanishingly rare): the box's near edge, straight ahead of the robot
    bad = ~ok(xy)
    if bad.any():
        xy[bad] = torch.tensor([x_range[0], 0.0], device=dev)

    root = asset.data.default_root_state[env_ids].clone()
    pos = env.scene.env_origins[env_ids].clone()
    pos[:, :2] += xy
    pos[:, 2] += root[:, 2]
    yaw = yaw_range[0] + (yaw_range[1] - yaw_range[0]) * torch.rand(n, device=dev)
    zero = torch.zeros(n, device=dev)
    quat = quat_mul(quat_from_euler_xyz(zero, zero, yaw), root[:, 3:7])   # world-frame yaw, then default rot
    asset.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)
