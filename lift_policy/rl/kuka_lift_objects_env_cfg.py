"""Lift tasks for the scanned objects (objects/<name>/), KUKA iiwa7 + HandUMI.

Identical to Lift-Cube-Kuka-HandUMI-v0 (rl/kuka_lift_env_cfg.py): same robot, table, observations, rewards,
goal ranges, reset ranges (x +-0.1 m, y +-0.25 m, no yaw), timing and PPO settings. Only the object changes:
  object       objects/<name>/usd/<name>.usd   (built by rl/build_object_usd.py from the object's URDF:
               textured visual mesh, convex-hull colliders, the URDF's mass and inertia)
  spawn        in the object's spawn orientation (rot below), 5 mm above its rest height (the cube spawns 31 mm
               above its rest height and drops; a light or tall object is steadier dropped from closer)
  lifted       object origin above the object's lift height - rewards, goal tracking and rl/eval.py

    Lift-JoyCon-Kuka-HandUMI-v0     objects/joycon_v3 (101.6 x 34.9 x 18.9 mm, 49 g), lying flat, grasped across
                                    34.9 mm. Rest height 9.5 mm, lifted above 0.04 m (as for the cube).
    Lift-Book-Kuka-HandUMI-v0       objects/book (box model 203 x 135 x 28 mm, 380 g), standing on its spine (the
                                    203 x 28 mm face; flat, its 135 mm narrowest span exceeds the 74 mm jaw), grasped
                                    across 28 mm. Rest height 67.5 mm, so lifted above 0.10 m (~3 cm of lift).

Logs: logs/rsl_rl/kuka_handumi_lift_<object>/.
"""

import json
from pathlib import Path

import gymnasium as gym

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass

from kuka_lift_env_cfg import KukaHandumiCubeLiftEnvCfg, KukaLiftCubePPORunnerCfg
from object_reset import reset_object_away_from_gripper

# "Far" variants (Lift-<Object>-Kuka-HandUMI-Far-v0): object start drawn from a wider box, at least
# FAR_MIN_GRIPPER_DIST (horizontal) from where the gripper tip starts, within FAR_MAX_BASE_DIST of the robot base,
# with a random yaw. The gripper tip starts at (0.694, -0.001, 0.294) m (forward kinematics of the start pose in
# isaac/calibration_result.yaml + the left_tcp offset). Stock reset for comparison: x 0.4-0.6, y +-0.25, no yaw.
FAR_RESET = dict(
    x_range=(0.30, 0.70), y_range=(-0.40, 0.40),
    gripper_xy=(0.694, -0.001), min_gripper_dist=0.25, max_base_dist=0.72,
    yaw_range=(-3.14159, 3.14159),
)

OBJECTS_DIR = Path(__file__).resolve().parents[1] / "objects"
UPRIGHT = (1.0, 0.0, 0.0, 0.0)
ON_SIDE_X90 = (0.70710678, 0.70710678, 0.0, 0.0)   # +90 deg about x: the URDF's y axis points up

# task name -> (object folder, URDF link name, spawn rotation (w, x, y, z), lift height in m)
OBJECTS = {
    "JoyCon": ("joycon_v3", "joycon", UPRIGHT, 0.04),
    "Book": ("book", "book", ON_SIDE_X90, 0.10),
}


def _rest_height(info, rot):
    """Height of the object origin above the table when resting in orientation rot (lowest collider corner)."""
    w, x, y, z = rot
    row_z = (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))   # z row of the rotation matrix
    lo, hi = info["collision_bbox_min"], info["collision_bbox_max"]
    corners = [(a, b, c) for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])]
    return -min(sum(r * p for r, p in zip(row_z, c)) for c in corners)


def object_cfg(folder, link, rot):
    info = json.loads((OBJECTS_DIR / folder / "usd" / f"{link}.json").read_text())
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, 0.0, _rest_height(info, rot) + 0.005], rot=list(rot)),
        spawn=UsdFileCfg(
            usd_path=str(OBJECTS_DIR / folder / "usd" / f"{link}.usd"),
            # same solver settings as the DexCube in Isaac Lab's lift task
            rigid_props=RigidBodyPropertiesCfg(
                solver_position_iteration_count=16, solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0, max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0, disable_gravity=False),
        ),
    )


def _make(task, folder, link, rot, lift_height):
    @configclass
    class EnvCfg(KukaHandumiCubeLiftEnvCfg):
        def __post_init__(self):
            super().__post_init__()
            self.scene.object = object_cfg(folder, link, rot)
            self.rewards.lifting_object.params["minimal_height"] = lift_height
            self.rewards.object_goal_tracking.params["minimal_height"] = lift_height
            self.rewards.object_goal_tracking_fine_grained.params["minimal_height"] = lift_height

    @configclass
    class EnvCfg_PLAY(EnvCfg):
        def __post_init__(self):
            super().__post_init__()
            self.scene.num_envs = 50
            self.scene.env_spacing = 2.5
            self.observations.policy.enable_corruption = False

    @configclass
    class PPORunnerCfg(KukaLiftCubePPORunnerCfg):
        experiment_name = f"kuka_handumi_lift_{task.lower()}"

    @configclass
    class FarEnvCfg(EnvCfg):
        def __post_init__(self):
            super().__post_init__()
            self.events.reset_object_position = EventTermCfg(
                func=reset_object_away_from_gripper, mode="reset",
                params={**FAR_RESET, "asset_cfg": SceneEntityCfg("object")})

    @configclass
    class FarEnvCfg_PLAY(FarEnvCfg):
        def __post_init__(self):
            super().__post_init__()
            self.scene.num_envs = 50
            self.scene.env_spacing = 2.5
            self.observations.policy.enable_corruption = False

    @configclass
    class FarPPORunnerCfg(KukaLiftCubePPORunnerCfg):
        experiment_name = f"kuka_handumi_lift_{task.lower()}_far"

    for name, cls in ((f"{task}EnvCfg", EnvCfg), (f"{task}EnvCfg_PLAY", EnvCfg_PLAY), (f"{task}PPORunnerCfg", PPORunnerCfg),
                      (f"{task}FarEnvCfg", FarEnvCfg), (f"{task}FarEnvCfg_PLAY", FarEnvCfg_PLAY),
                      (f"{task}FarPPORunnerCfg", FarPPORunnerCfg)):
        cls.__name__ = cls.__qualname__ = name
        globals()[name] = cls
    for task_id, env_cls, runner in (
            (f"Lift-{task}-Kuka-HandUMI-v0", f"{task}EnvCfg", f"{task}PPORunnerCfg"),
            (f"Lift-{task}-Kuka-HandUMI-Play-v0", f"{task}EnvCfg_PLAY", f"{task}PPORunnerCfg"),
            (f"Lift-{task}-Kuka-HandUMI-Far-v0", f"{task}FarEnvCfg", f"{task}FarPPORunnerCfg"),
            (f"Lift-{task}-Kuka-HandUMI-Far-Play-v0", f"{task}FarEnvCfg_PLAY", f"{task}FarPPORunnerCfg")):
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            kwargs={"env_cfg_entry_point": f"{__name__}:{env_cls}",
                    "rsl_rl_cfg_entry_point": f"{__name__}:{runner}"},
            disable_env_checker=True,
        )


for _task, (_folder, _link, _rot, _lift) in OBJECTS.items():
    _make(_task, _folder, _link, _rot, _lift)
