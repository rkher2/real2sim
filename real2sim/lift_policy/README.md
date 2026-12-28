# KUKA + HandUMI grasp-and-lift policies (scanned objects)

PPO (rsl-rl) policies for a KUKA iiwa7 arm with a HandUMI gripper in Isaac Lab 2.3.2. They lift objects from this
repo. Setup notes and the success criterion are in [docs/LIFT_POLICY.md](../docs/LIFT_POLICY.md).

The base task code (robot, `rl/train.py`, `rl/eval.py`, `rl/kuka_lift_env_cfg.py`) lives in a separate **private**
lab repo, `setup_simulation`, and is **not** included here. This folder holds only what we added on top of it. To run
anything here, copy these files into a `setup_simulation` checkout at the same paths.

```
rl/kuka_lift_objects_env_cfg.py   Lift-<Object>-Kuka-HandUMI-v0 and -Far-v0 tasks (JoyCon, Book), same as the cube task except the object
rl/build_object_usd.py            objects/<name>/<name>.urdf -> instanceable USD (textured visual, convex-hull colliders, URDF mass/inertia)
rl/object_reset.py                reset helper for the object tasks
oscar/*.sbatch, eval_far.sh       Apptainer + Slurm scripts: container build, object USD build, train, eval/video
runs/<task>/<run>/                final checkpoint, eval.json, train_summary.json, params/{env,agent}.yaml
media/                            evaluation videos (mp4 + gif) of the policies below
```

Only the final checkpoint of each completed run is kept. Intermediate checkpoints, TensorBoard training curves and
aborted 1-iteration smoke runs were left out. `params/env.yaml` contains absolute Oscar paths from the training machine.

## Results (eval.json, 2048 episodes each)
Success = grasped and lifted. Goal-point precision is not the criterion (see the docs).

| task | run | checkpoint | lifted | ended early | mean goal dist |
|---|---|---|---|---|---|
| Lift-Cube-Kuka-HandUMI-v0 | kuka_handumi_lift/2026-11-18_21-10-06 | model_1499.pt | 100 % | 0 % | 7.2 cm |
| Lift-Cube-Kuka-HandUMI-v0 | kuka_handumi_lift/2026-11-19_02-34-06 | model_2999.pt | 99.9 % | 0.05 % | 8.5 cm |
| Lift-JoyCon-Kuka-HandUMI-v0 | kuka_handumi_lift_joycon/2026-11-19_03-32-43 | model_2999.pt | 99.4 % | 0.15 % | 8.0 cm |
| Lift-Book-Kuka-HandUMI-v0 | kuka_handumi_lift_book/2026-11-19_11-58-44 | model_2999.pt | 94.1 % | 0 % | 35.1 cm |
| Lift-JoyCon-Kuka-HandUMI-Far-v0 | kuka_handumi_lift_joycon_far/2026-12-02_17-47-53 | model_1499.pt | 92.9 % | 3.7 % | 12.0 cm |
| Lift-Book-Kuka-HandUMI-Far-v0 | kuka_handumi_lift_book_far/2026-12-02_18-22-43 | model_1499.pt | 20.4 % | 4.7 % | 44.3 cm |

The "Far" tasks start the object in a wider box (x 0.30-0.70 m, y ±0.40 m, random yaw), at least 25 cm from the gripper tip (stock: x 0.4-0.6, y ±0.25, no yaw); see `rl/kuka_lift_objects_env_cfg.py`.

## Evaluate a checkpoint (inside a setup_simulation checkout)
```bash
sbatch oscar/eval_lift.sbatch --task Lift-JoyCon-Kuka-HandUMI-v0 --run logs/rsl_rl/kuka_handumi_lift_joycon/2026-11-19_03-32-43          # -> eval.json
sbatch oscar/eval_lift.sbatch --task Lift-JoyCon-Kuka-HandUMI-v0 --run logs/rsl_rl/kuka_handumi_lift_joycon/2026-11-19_03-32-43 --video  # -> media/
```
(copy `runs/<task>/<run>/` to `logs/rsl_rl/<task>/<run>/` first)
