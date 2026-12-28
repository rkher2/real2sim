import runpy, sys, numpy as np
ns = runpy.run_path("scene.py")
scene = ns["scene"]
sim = scene.build(control_mode="joint_position")
h = sim.handles.objects["cabinet"]
print("parts", h.parts, "joints", list(h.joints))
m = sim.model
for name, b in h.parts.items():
    print(f"  {name}: mass {m.body_mass.numpy()[b]:.3f} com {np.round(m.body_com.numpy()[b],4)}")
q = lambda: ns["drawer_q"](sim)
bq0 = sim.pipeline.state_0.body_q.numpy().copy()
sim.run(150).sync()
bq1 = sim.pipeline.state_0.body_q.numpy()
print("rest 3 s: drawer q", round(q(), 5), "max body drift mm", round(1000*np.abs(bq1[:, :3]-bq0[:, :3]).max(), 3))
gen = ns["release_test"](sim)
for _ in gen: sim.run(1)
fl = sim.follow_log; print("pull end q", round(fl[-1][2],4), "peak spring force N", round(max(abs(r[3]) for r in fl),2))
c = sim.coast_log; print("coast: q at release+0.2/0.5/1/3 s", [round(c[i][1],4) for i in (9,24,49,149)])
rail = h.joint("rail") if "rail" in h.joints else None
if rail: print("rail q", round(float(rail.coordinate_from_bodies(sim.pipeline.state_0.body_q.numpy())),4), "drawer q", round(q(),4))
