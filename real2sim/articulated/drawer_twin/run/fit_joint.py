"""Replays the clips' opening profiles in sim and compares; sweeps the slides' damping and friction.

python run/fit_joint.py [quick]   (from the twin folder)  -> run/fit_joint.json
"""
import json, runpy, sys, time
from pathlib import Path
import numpy as np
import robosimstudio as rss

ns = runpy.run_path("scene.py")
TRAJ = ns["TRAJ"]
HERE = Path(".").resolve()


def build(damping, friction):
    sc = rss.Scene(cell="void", name="drawer", physics=rss.MUJOCO_500HZ)
    sc.add(rss.articulated(name="cabinet", asset=str(HERE / "assets" / "drawer.usda"), at=(0, 0, 0.0005), fixed_base=False,
                           joints=(rss.JointSpec(name="drawer", q=0.0, damping=damping, friction=friction),)))
    return sc.build(control_mode="joint_position")


def play(sim, gen):
    for _ in gen:
        sim.run(1)


def replay(sim, clip, stiffness):
    q0 = TRAJ[clip]["q"][0]
    if q0 > 0:  # start where the clip starts: pull it there first, then let it settle
        play(sim, ns["follow"](sim, [0, 1.5], [0, q0], settle=0.5, stiffness=stiffness))
    play(sim, ns["follow"](sim, TRAJ[clip]["t"], TRAJ[clip]["q"], settle=0.0, stiffness=stiffness))
    log = np.array(sim.follow_log)
    return log


out = {"runs": []}
quick = len(sys.argv) > 1
grid = [(2.0, 1.0)] if quick else [(0.5, 0.3), (2.0, 1.0), (8.0, 1.0), (2.0, 3.0), (20.0, 3.0)]
K = 20000.0
for damping, friction in grid:
    t0 = time.time()
    rec = {"damping": damping, "friction": friction}
    for clip in TRAJ:
        sim = build(damping, friction)
        log = replay(sim, clip, K)
        t, qt, qs, f = log.T
        # observed samples vs sim at the same instants
        obs_t = np.asarray(TRAJ[clip]["t"]); obs_q = np.asarray(TRAJ[clip]["q"])
        sim_at = np.interp(obs_t, t, qs)
        # the force a hand has to put on the drawer for this motion: m_eff q'' + c q' + f sign(q'), from the sim's own q(t)
        m_eff = 5.692 + 0.25 * 0.700   # the rail moves at half speed: its mass counts a quarter
        from scipy.signal import savgol_filter
        dt = float(np.median(np.diff(t)))
        v = savgol_filter(qs, 11, 3, deriv=1, delta=dt); a = savgol_filter(qs, 11, 3, deriv=2, delta=dt)
        inside = (qs > 0.003) & (qs < 0.530)
        hand = np.where(inside, m_eff * a + damping * v + friction * np.sign(v) * (np.abs(v) > 0.01), 0.0)
        f = hand
        rec[clip] = {"peak_speed_m_s": float(np.max(np.abs(v))), "rms_mm": float(1000 * np.sqrt(np.mean((sim_at - obs_q) ** 2))),
                     "max_err_mm": float(1000 * np.max(np.abs(sim_at - obs_q))),
                     "peak_hand_force_N": float(np.max(np.abs(f))), "rms_hand_force_N": float(np.sqrt(np.mean(f[np.abs(v)>0.02]**2))), "q_min": float(qs.min()), "q_max": float(qs.max()),
                     "series": {"t": t[::5].round(3).tolist(), "q_sim": qs[::5].round(4).tolist(), "q_target": qt[::5].round(4).tolist(),
                                "force": f[::5].round(2).tolist()}}
    sim = build(damping, friction)
    play(sim, ns["release_test"](sim))
    c = np.array(sim.coast_log)
    rec["release"] = {"q_at_release": float(sim.follow_log[-1][2]), "q_final": float(c[-1, 1]),
                      "coast_mm": float(1000 * (c[-1, 1] - sim.follow_log[-1][2])),
                      "stop_s": float(c[np.argmax(np.abs(np.diff(c[:, 1], prepend=c[0, 1])) < 1e-5), 0])}
    rec["wall_s"] = round(time.time() - t0, 1)
    print(damping, friction, {c: {k: round(v, 2) for k, v in rec[c].items() if k != "series"} for c in TRAJ}, {k: round(v, 3) for k, v in rec["release"].items()}, rec["wall_s"], "s", flush=True)
    out["runs"].append(rec)

# limits: drive past both ends
sim = build(2.0, 1.0)
play(sim, ns["follow"](sim, [0, 1.5, 3.0], [0, 0.70, 0.70], settle=0.5, stiffness=K))
qmax = max(r[2] for r in sim.follow_log); f_end = sim.follow_log[-1][3]
play(sim, ns["follow"](sim, [0, 1.5, 3.0], [0.533, -0.10, -0.10], settle=0.5, stiffness=K))
qmin = min(r[2] for r in sim.follow_log)
out["limits"] = {"q_max_when_pulled_to_0.70": qmax, "spring_force_at_stop_N": f_end, "q_min_when_pushed_to_-0.10": qmin}
print("limits", {k: round(v, 4) for k, v in out["limits"].items()})
json.dump(out, open("run/fit_joint.json", "w"))
