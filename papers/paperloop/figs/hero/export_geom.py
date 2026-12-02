"""Export the TRUE vehicle geometry used by the hydroid study (hydroid.gen.named designs, hydroid.planar thruster
layout, hydroid.tasks eight reference) to vehicles.json for the Blender hero build. Read-only use of the repo.
Run: PYTHONPATH=~/hydroid JAX_PLATFORMS=cpu ~/.cache/hydroid-venv/bin/python export_geom.py"""
import json, os
import numpy as np
from hydroid.gen import named, geom
from hydroid import planar, tasks

out = {}
# ---- ROV: BlueROV2 Heavy through the grammar (frame, tubes, foam, ballast, 8 thrusters)
d = named.design("bluerov2_heavy")
out["rov"] = dict(
    params=named.bluerov2_heavy_params(),
    prims=[dict(name=p.name, kind=p.kind, pos=list(map(float, p.pos)), dims=list(map(float, p.dims)), axis=p.axis,
                porosity=p.porosity, role=p.role) for p in d.prims],
    thrusters=[dict(name=t.name, pos=list(map(float, t.pos)), dir=list(map(float, t.dir))) for t in d.thrusters],
    cg=geom.mass_props(d.prims)["cg"].tolist(), m=float(geom.mass_props(d.prims)["m"]))
# horizontal thruster layout actually used by the study's planar ROV model (published profile)
v = planar.bluerov2_heavy()
B = v.params["B"]
out["rov"]["planar_layout_B"] = np.asarray(B).tolist()
out["rov"]["planar_layout"] = [(0.1342, 0.098, 0.7431, -0.6691), (0.1342, -0.0973, 0.7431, 0.6691),
                               (-0.1534, 0.0969, -0.6691, -0.7431), (-0.1534, -0.0963, -0.6691, 0.7431)]
# ---- Catamaran: owner RoboBoat cat
d = named.design("roboboat_cat")
out["cat"] = dict(params=named.roboboat_cat_params(), hull=d.hull,
                  prims=[dict(name=p.name, kind=p.kind, pos=list(map(float, p.pos)), dims=list(map(float, p.dims)),
                              role=p.role) for p in d.prims if p.role in ("payload", "thruster")],
                  thrusters=[dict(name=t.name, pos=list(map(float, t.pos)), dir=list(map(float, t.dir)), depth=t.depth)
                             for t in d.thrusters])
# ---- Torpedo: REMUS 100 (Myring hull + cruciform fins + stern prop)
d = named.design("remus100")
x, r = geom.myring_table(d.hull, 241)
out["auv"] = dict(params=named.remus100_params(), hull=d.hull, x=x.tolist(), r=r.tolist(),
                  fins=[dict(name=f.name, pos=list(map(float, f.pos)), span=f.span, chord=f.chord,
                             thickness=f.thickness, orient=f.orient) for f in d.fins],
                  thrusters=[dict(name=t.name, pos=list(map(float, t.pos)), dir=list(map(float, t.dir)),
                                  prop_d=t.prop_d) for t in d.thrusters])
# ---- figure-eight REFERENCE path of the control suite (tasks.thr_tasks, ROV, pool18x12): world frame, start at 0
tk = tasks.thr_tasks(v)["eight"]["ref"]
out["eight_ref"] = dict(xy=tk[:, :2].tolist(), note="reference path of the 'eight' task (hydroid/tasks.py, "
                        "A = 0.3 L, EIGHT_FRAC = 0.6), not an executed trajectory", arena=list(v.arena))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vehicles.json"), "w"), indent=1,
          default=float)
print("ok", {k: len(json.dumps(v_, default=float)) for k, v_ in out.items()})
