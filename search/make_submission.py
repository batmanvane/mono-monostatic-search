"""Round a float body to integer half-spaces, build run.py from the template, and run it.
usage: make_submission.py BODY.json OUTDIR [--scale S]"""
import argparse, json, os, subprocess, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from slp import evaluate, combinatorics

ap = argparse.ArgumentParser()
ap.add_argument("body"); ap.add_argument("outdir"); ap.add_argument("--scale", type=int, default=10**8)
a = ap.parse_args()
b = np.array(json.load(open(a.body)), float)
ev = evaluate(b)
assert ev["ok"] and ev["S"] == 1 and ev["U"] == 1
b = ev["a"]                                   # centred on the centroid
# normalise the size: mean distance of the planes from the centroid = 1
b = b * np.mean(1.0 / np.linalg.norm(b, axis=1))
S = a.scale
planes = [[int(round(S * x)) for x in row] + [S] for row in b]
bi = np.array([[p[0] / p[3], p[1] / p[3], p[2] / p[3]] for p in planes])
ev2 = evaluate(bi)
assert ev2["ok"] and ev2["S"] == 1 and ev2["U"] == 1 and ev2["worst"] > 0, "rounding destroyed the property"
print("F", len(bi), "V", len(ev2["Vc"]), "float min margin after rounding %.3e" % ev2["worst"])
comb = combinatorics(bi)
triples = sorted(tuple(sorted(int(x) for x in t)) for t in comb["trip"])
assert len(set(triples)) == len(triples) == 2 * len(bi) - 4, "not a simple polytope"
tpl = open(os.path.join(HERE, "verifier_template.py")).read()
pl = "[\n" + "".join("    (%d, %d, %d, %d),\n" % tuple(p) for p in planes) + "]"
rows = []
for i in range(0, len(triples), 8):
    rows.append("    " + " ".join("(%d, %d, %d)," % t for t in triples[i:i + 8]))
tr = "[\n" + "\n".join(rows) + "\n]"
src = tpl.replace("__PLANES__", pl).replace("__TRIPLES__", tr)
os.makedirs(a.outdir, exist_ok=True)
open(os.path.join(a.outdir, "run.py"), "w").write(src)
t0 = time.time()
r = subprocess.run([sys.executable, "-I", os.path.join(a.outdir, "run.py")], capture_output=True, text=True)
print("exit", r.returncode, "time %.1fs" % (time.time() - t0))
print(r.stderr.strip()[-600:]); print(r.stdout.strip()[-200:])
