# Grasp-and-lift policies for the scanned objects (notes)

The objects in this repo are also used to train reinforcement-learning grasp-and-lift policies (KUKA arm + HandUMI
gripper, PPO via rsl-rl) in Isaac Lab. That code lives in a separate **private** lab repository (`setup_simulation`),
so that code is not here. What we added on top of it (object task configs, USD builder, Oscar job scripts),
the final checkpoints, eval results and videos are in [`lift_policy/`](../lift_policy/README.md).

## Setup on Oscar
- Container: Isaac Lab 2.3.2 (Isaac Sim 5.1), built once as an Apptainer image on scratch:
  `apptainer build isaac-lab_2.3.2.sif docker://nvcr.io/nvidia/isaac-lab:2.3.2` (CPU batch job, ~2 h, layer cache on
  scratch because home is small). The same image runs this repo's drawer benchmark (`slurm/isaaclab232_env.sh`).
- Jobs: train / evaluate / record video as `sbatch` scripts on 24 GB GPUs (`a5000|a5500|geforce3090`), 8 CPUs, 48 GB.
  Container flags: `--nv --cleanenv --containall`, `--home` on a scratch cache dir, Kit cache/data/logs bound to
  scratch with a per-job Kit data dir (shared Kit data between concurrent jobs crashes Kit at startup).
- Default training: 4,096 envs, 1,500 PPO iterations, about 3 h on an A5000.

## Objects and success criterion
- Trained: cube, Joy-Con (lying flat), book (standing on its spine: lying flat it is wider than the 74 mm jaw).
  Pencil and baseball are excluded.
- **Success = the object is grasped and lifted** (`lifted` / `ended_early` in the evaluation's `eval.json`).
  Cube and Joy-Con policies lift ~99–100 % of episodes. They reach the commanded goal point less precisely than the
  upstream README reports (7–9 cm vs 1.7 cm; software verified identical, cause unknown); goal precision is not the
  criterion here.
