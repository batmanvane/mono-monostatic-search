"""Seeds for the feature family: (1) the feasible smooth bodies with the tip vertex at their highest point, (2) the
116-face polyhedron rotated so that its balancing corner points along a mesh vertex, decomposed into base plane,
tip bump and smooth rest. usage (from mm/): python smooth/seed_features.py"""
import glob
import json
import math
import sys
import numpy as np
sys.path.insert(0, "smooth")
sys.path.insert(0, ".")
from features import FeatureEvaluator, NX
from slp import evaluate

seeds = {}
# (1) smooth feasible bodies from phase 2
for f in sorted(glob.glob("smooth/runs/o_*/run*.json")):
    d = json.load(open(f))
    i = d["info"]
    if not (i["nmin"] == 1 and i["nmax"] == 1 and i["nsad"] == 0):
        continue
    E0 = FeatureEvaluator(level=5, L=8)
    r = E0(np.array([d["c"]]), full=True)
    tip = int(np.argmax(r["rho"][0]))
    E = FeatureEvaluator(level=5, L=8, tip=tip)
    G = r["G"][0]
    # base far away, opposite to the tip
    m = -E.W_np[tip]
    seeds[f] = dict(tip=tip, x=E.x_from_smooth(np.array(d["c"]), a=0.003, th0=0.5, m=m, d=10.0).tolist())
# (2) the 116-face body
b = np.array(json.load(open("upstream/planes116_polish.json")))
ev = evaluate(b)
a_, V = ev["a"], ev["Vc"]
h = 1 / np.linalg.norm(a_, axis=1)
n = a_ * h[:, None]
apx = V[ev["apex"]] / np.linalg.norm(V[ev["apex"]])
E = FeatureEvaluator(level=5, L=8)
target = E.W_np[E.tip]
v = np.cross(apx, target); s = np.linalg.norm(v); cth = apx @ target
K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
Rm = np.eye(3) + K + K @ K * ((1 - cth) / s ** 2)
nR = n @ Rm.T
dots = E.W_np @ nR.T
rr = np.where(dots > 0, h[None, :] / np.maximum(dots, 1e-300), np.inf).min(axis=1)
mR = nR[ev["root"]]
base = (E.W_np @ mR) > 0
on_base = base & (np.abs(rr * (E.W_np @ mR) - h[ev["root"]]) < 1e-6)
best = None
thA = np.arccos(np.clip(E.W_np @ target, -1, 1))
for a in (0.2, 0.4, 0.7, 1.0, 1.5, 2.0):
    for th0 in (0.3, 0.5, 0.7, 0.9, 1.2):
        bump = np.maximum(0, 1 - thA / th0) ** 2
        y = np.log(rr) - np.log(1 + a * bump)
        w = ~on_base
        c, *_ = np.linalg.lstsq(E.Y_np[w], y[w], rcond=None)
        res = float(np.sqrt(np.mean((E.Y_np[w] @ c - y[w]) ** 2)))
        if best is None or res < best[0]:
            best = (res, a, th0, c)
res, a, th0, c = best
x = E.x_from_smooth(c, a=a, th0=th0, m=mR, d=h[ev["root"]])
seeds["poly116"] = dict(tip=E.tip, x=x.tolist())
print("116 fit: rms %.4f a %.2f th0 %.2f d %.3f" % (res, a, th0, h[ev["root"]]))
json.dump(seeds, open("smooth/seeds_features.json", "w"))
for k, s_ in seeds.items():
    Ek = FeatureEvaluator(level=5, L=8, tip=s_["tip"])
    r = Ek.evaluate_x(np.array([s_["x"]]))
    print("%-45s tip %5d | proxy %7.1f min %d max %d sad %d conv %.2e pers %.3f ratio %.3f" % (
        k[-45:], s_["tip"], r["proxy"][0], r["nmin"][0], r["nmax"][0], r["nsad"][0], r["conv"][0], r["pers"][0], r["hratio"][0]))
