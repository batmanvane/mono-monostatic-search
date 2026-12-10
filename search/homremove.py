"""Reverse homotopy from the valid 116-face body: remove one face, find the smallest offset box r of the reference
point for which the 115-face body can be made valid (planes and point optimised together), then try to shrink r to
zero by deforming the planes (homotopy.py's loop, without growth).
usage: homremove.py OUTDIR FACE [FACE ...]"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
from homotopy import slp_off, evaluate_off
from slp import evaluate, prune

LADDER = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


def main():
    out = sys.argv[1]; faces = [int(x) for x in sys.argv[2:]]
    os.makedirs(out, exist_ok=True)
    b0 = np.array(json.load(open("upstream/planes116_polish.json")), float)
    b0 = evaluate(b0, acyclic=False)["a"].copy()
    root = evaluate(b0, acyclic=False)["root"]
    log = open(os.path.join(out, "log.txt"), "a")
    say = lambda *x: (log.write(time.strftime("%H:%M:%S ") + " ".join(str(y) for y in x) + "\n"), log.flush())
    for i in faces:
        if i == root:
            continue
        b = prune(np.delete(b0, i, axis=0))
        if b is None:
            continue
        found = None
        for r in LADDER:
            b1, o1, e1 = slp_off(b, np.zeros(3), r, iters=200, target=1e-6)
            if e1 is not None and e1["worst"] > 1e-8 and e1["S"] == 1 and e1["U"] == 1:
                found = (r, b1, o1, e1); break
        if not found:
            say("face %d: not valid up to r = %.0e" % (i, LADDER[-1])); continue
        r, b, o, e = found
        say("face %d: valid at r = %.0e (|o|/size %.2e, worst %.2e); shrinking" % (i, r, np.linalg.norm(o) / e["size"], e["worst"]))
        f = 0.2
        while r > 1e-9 and f > 2e-3:
            rt = r * (1 - f)
            b2, o2, e2 = slp_off(b, o, rt, iters=80, target=1e-6)
            if e2 is not None and e2["worst"] > 1e-9 and e2["S"] == 1 and e2["U"] == 1:
                b, o, e, r = b2, o2, e2, rt; f = min(f * 1.5, 0.6)
            else:
                f /= 2
        say("face %d: smallest r reached %.2e (|o|/size %.2e)" % (i, r, np.linalg.norm(o) / e["size"]))
        json.dump(dict(b=b.tolist(), o=o.tolist(), r=r), open(os.path.join(out, "face%03d.json" % i), "w"))
        if r <= 1e-9:
            json.dump(b.tolist(), open(os.path.join(out, "VALID_F%d_face%d.json" % (len(b), i)), "w")); say("VALID")


if __name__ == "__main__":
    main()
