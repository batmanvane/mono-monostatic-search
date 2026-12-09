"""Evaluate a weak_lp.py result: distribution of phi (value under the weakened centroid condition), the closest
cases, and for their bodies the EXACT numbers of equilibria under the true homogeneous centroid.
usage: evaluate_weak.py RESULT.json [TOP]"""
import json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(sys.argv[1])); top = int(sys.argv[2]) if len(sys.argv) > 2 else 5
res = d["results"]; keys = list(res)
v = np.array([res[k]["value"] for k in keys]); sl = np.array([res[k]["slender"] for k in keys]); sh = np.array([res[k]["g_shift"] for k in keys])
print("== %s faces only, weakened centroid (mode %s): %d of %d cases, %d starts each%s" % (d["type"], d["mode"], len(keys), d["ncases"], d["starts"],
      "" if not d.get("stopped") else "  (STOPPED: %s)" % d["stopped"]))
q = np.percentile(v, [0, 25, 50, 75, 100])
print("   value per case: worst %.4f | quartiles %.4f / %.4f / %.4f | closest %.4f" % tuple(q))
print("   feasible under the weakened condition (value > 0): %d | within 0.001: %d | within 0.01: %d | within 0.1: %d | within 0.3: %d" % (
    (v > 0).sum(), (v > -1e-3).sum(), (v > -1e-2).sum(), (v > -0.1).sum(), (v > -0.3).sum()))
order = np.argsort(-v)
print("   closest 20: slenderness", np.round(sl[order[:20]], 0).astype(int).tolist())
print("   closest 20: distance of the relaxed point from the true centroid / diameter", np.round(sh[order[:20]], 3).tolist())
tmp = os.path.join(HERE, "..", "..", ".tmp", "graphc_weak_top_%s_%s.json" % (d["type"], d["mode"]))
json.dump({keys[i]: dict(body=res[keys[i]]["body"]) for i in order[:top]}, open(tmp, "w"))
for i in order[:top]:
    r = res[keys[i]]
    out = subprocess.run([sys.executable, os.path.join(HERE, "exact_counts.py"), tmp, keys[i]], capture_output=True, text=True)
    line = (out.stdout.strip().splitlines() or [out.stderr.strip()[-200:]])[-1]
    b = np.array(r["body"])
    print("   case %s value %.5f slender %.0f point shift %.3f fpar %s\n      true centroid, exact: %s" % (
        keys[i], r["value"], r["slender"], r["g_shift"], r["fpar"], line.split("| exact ")[-1] if "exact" in line else line))
print("   closest body:", np.round(np.array(res[keys[order[0]]]["body"]), 5).tolist())
