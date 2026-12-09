"""Trend with slenderness for the closest cases of a result file: best value under caps 10, 30, 100, 300, 1000, 3000.
usage: trend.py RESULT.json NCASES STARTS OUT.json     (single process)"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import treecase

d = json.load(open(sys.argv[1])); ncase = int(sys.argv[2]); nst = int(sys.argv[3])
tp = treecase.Type(d["type"])
rng = np.random.default_rng(99)
pool = tp.base_pool(120, rng)
res = d["results"]
keys = sorted(res, key=lambda k: -res[k]["value"])[:ncase]
CAPS = [10, 30, 100, 300, 1000, 3000]
out = {}
for k in keys:
    fpar, vpar = res[k]["fpar"], res[k]["vpar"]
    row = []; carry = []
    for cap in CAPS:
        st = treecase.random_starts(tp, pool, nst, float(cap), rng) + carry
        if cap >= d["cap"]:
            st.append(np.array(res[k]["body"]))
        r = treecase.solve_case(tp, fpar, vpar, st, float(cap), maxiter=400)
        r.sort(key=lambda x: -x[0])
        row.append(dict(cap=cap, value=r[0][0], slender=r[0][2], body=r[0][1].tolist()))
        carry = [r[0][1]]
    out[k] = dict(fpar=fpar, vpar=vpar, rows=row)
    print("case", k, "fpar", fpar, "vpar", vpar, "\n   " + " | ".join("cap %d: %.4f (at %.0f)" % (x["cap"], x["value"], x["slender"]) for x in row), flush=True)
json.dump(dict(type=d["type"], kind=d["kind"], results=out), open(sys.argv[4], "w"))
# shape of the most slender best body: principal extents
for k in keys[:2]:
    b = np.array(out[k]["rows"][-1]["body"])
    from scipy.spatial import ConvexHull
    eq = ConvexHull(b).equations; V = -eq[:, :3] / eq[:, 3:4]
    ext = np.sqrt(np.sort(np.linalg.eigvalsh(np.cov(V.T))))
    print("case", k, "at cap", CAPS[-1], "principal extents (smallest = 1): %.1f : %.1f : %.1f" % tuple(ext / ext[0]),
          "->", "needle" if ext[1] / ext[0] < (ext[2] / ext[0]) ** 0.5 else "plate")
