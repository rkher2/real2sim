#!/bin/bash
# Metrics + videos for the Dec 2 "far" runs. Submits 4 jobs via oscar/eval_lift.sbatch. Run from the repo root:
#   bash oscar/eval_far.sh
set -euo pipefail
cd "$(dirname "$0")/.."
JC=logs/rsl_rl/kuka_handumi_lift_joycon_far/2026-12-02_17-47-53
BK=logs/rsl_rl/kuka_handumi_lift_book_far/2026-12-02_18-22-43
sbatch oscar/eval_lift.sbatch --task Lift-JoyCon-Kuka-HandUMI-Far-v0 --run $JC            # -> $JC/eval.json
sbatch oscar/eval_lift.sbatch --task Lift-JoyCon-Kuka-HandUMI-Far-v0 --run $JC --video    # -> media/lift_*joycon_far*.mp4/.gif
sbatch oscar/eval_lift.sbatch --task Lift-Book-Kuka-HandUMI-Far-v0   --run $BK
sbatch oscar/eval_lift.sbatch --task Lift-Book-Kuka-HandUMI-Far-v0   --run $BK --video
