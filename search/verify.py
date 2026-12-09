"""Polish a feasible body (max-min SLP), write the exact verifier with make_submission.py and run it.
usage: verify.py BODY.json OUTDIR   -> prints VERIFIED F or FAILED"""
import json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slp import evaluate, slp
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
b = json.load(open(src))
if isinstance(b, dict):
    b = b["b"]
b = np.array(b, float)
bb, _, ev = slp(b, iters=600, verbose=False)
print("polished: F %d S %d U %d worst %.3e" % (len(bb), ev["S"], ev["U"], ev["worst"]), flush=True)
if not (ev["S"] == 1 and ev["U"] == 1 and ev["worst"] > 0):
    print("FAILED (polish)"); sys.exit(1)
pj = os.path.join(out, "body_polished.json")
json.dump(bb.tolist(), open(pj, "w"))
here = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, os.path.join(here, "make_submission.py"), pj, out], capture_output=True, text=True)
print(r.stdout[-400:], r.stderr[-400:])
r2 = subprocess.run(["python3", "-I", os.path.join(out, "run.py")], capture_output=True, text=True, timeout=600)
print(r2.stdout[-300:])
last = r2.stdout.strip().splitlines()[-1] if r2.stdout.strip() else ""
if r2.returncode == 0 and last.startswith('{"interval"'):
    print("VERIFIED", json.loads(last)["interval"][1]); sys.exit(0)
print("FAILED (exact check)", r2.returncode, r2.stderr[-300:]); sys.exit(1)
