#!/usr/bin/env python3
"""summarize.py RESULTS.jsonl [MORE.jsonl ...] -> markdown table: mean env-steps/s over runs, min-max spread,
ratio to box:box_plain. Pass all per-run files (one per parallel job)."""
import json, sys
from collections import defaultdict
from statistics import mean

rows = [json.loads(l) for f in sys.argv[1:] for l in open(f) if l.strip()]
groups = defaultdict(list)
for r in rows: groups[(r['camera'], r['case'])].append(r)
base = {cam: mean(x['env_steps_per_s'] for x in groups[(cam, 'box:box_plain')]) if (cam, 'box:box_plain') in groups else None
        for cam in (False, True)}
r0 = rows[0]
print(f"GPU: {r0.get('gpu', '?')}   envs: {r0['envs']}   steps/run: {r0.get('steps', '?')}   "
      f"physics 240 Hz, 4 substeps/env-step\n")
print('| case (collision:visual) | camera | runs | env-steps/s (mean) | spread (min–max) | vs box:box_plain | real-time × | obj disp. m |')
print('|---|---|---|---|---|---|---|---|')
for cam in (False, True):
    for (c, case), rs in groups.items():
        if c != cam: continue
        v = [x['env_steps_per_s'] for x in rs]; m = mean(v); b = base[cam]
        print(f"| {case} | {'%dpx tiled' % rs[0]['cam_px'] if cam else 'off'} | {len(v)} | {m:,.0f} | "
              f"{min(v):,.0f}–{max(v):,.0f} (±{(max(v) - min(v)) / 2 / m * 100:.1f}%) | "
              f"{(m / b if b else float('nan')):.2f} | {mean(x['realtime_factor'] for x in rs):.1f} | "
              f"{mean(x.get('obj_xy_disp_mean_m', float('nan')) for x in rs):.3f} |")
