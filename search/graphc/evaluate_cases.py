"""Distribution of the best value per case, the closest cases, and an exact count of equilibria for the closest.
usage: evaluate_cases.py RESULT.json [TOP]
value = largest smallest margin found for the case (> 0 would mean: all conditions of the case hold)."""
import json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(sys.argv[1]))
top = int(sys.argv[2]) if len(sys.argv) > 2 else 5
res = d["results"]
keys = list(res)
v = np.array([res[k]["value"] for k in keys]); sl = np.array([res[k]["slender"] for k in keys])
print("== %s %s: %d of %d cases, %d starts each, slenderness cap %g%s" % (d["type"], d["kind"], len(keys), d["ncases"], d["starts"], d["cap"],
      "" if not d.get("stopped") else "  (STOPPED: %s)" % d["stopped"]))
q = np.percentile(v, [0, 25, 50, 75, 100])
print("   best value per case: worst case %.4f | quartiles %.4f / %.4f / %.4f | closest case %.4f" % tuple(q))
print("   cases with value > 0 (feasible): %d | within 0.001: %d | within 0.01: %d | within 0.1: %d | within 0.3: %d" % (
    (v > 0).sum(), (v > -1e-3).sum(), (v > -1e-2).sum(), (v > -0.1).sum(), (v > -0.3).sum()))
print("   closest %d cases: slenderness at their best body" % min(20, len(v)), np.round(np.sort(sl[np.argsort(-v)[:20]]), 1).tolist())
# trend with slenderness: best value over all cases per slenderness band
bands = ["0-10", "10-30", "30-100", "100-1e+09"]
row = []
for b in bands:
    x = [res[k]["by_slender"].get(b) for k in keys]
    x = [y for y in x if y is not None]
    row.append("%s: %.4f (%d cases)" % (b, max(x), len(x)) if x else "%s: -" % b)
print("   best value by slenderness band (R_max/h_min): " + " | ".join(row))
order = np.argsort(-v)[:top]
tmp = os.path.join(HERE, "..", "..", ".tmp", "graphc_top_%s_%s.json" % (d["type"], d["kind"]))
json.dump({keys[i]: dict(body=res[keys[i]]["body"]) for i in order}, open(tmp, "w"))
for i in order:
    r = res[keys[i]]
    out = subprocess.run([sys.executable, os.path.join(HERE, "exact_counts.py"), tmp, keys[i]], capture_output=True, text=True)
    line = (out.stdout.strip().splitlines() or [out.stderr.strip()[-200:]])[-1]
    print("   case %s value %.5f slender %.1f fpar %s vpar %s\n      exact: %s" % (keys[i], r["value"], r["slender"], r["fpar"], r["vpar"], line.split("| exact ")[-1] if "exact" in line else line))
i = order[0]
print("   closest body (rows b_i of b_i.x <= 1):", np.round(np.array(res[keys[i]]["body"]), 5).tolist())
