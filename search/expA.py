"""Experiment A: needle-limit monostable body at finite thickness (S=1, U=2), cut near one end, repair by SLP-L1."""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "monostable"))
from slp import slp, slp_l1, evaluate, prune

def needle(p, q, eps):
    rs = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "monostable", "runs", "tree", f"p{p}q{q}c0.jsonl"))]
    best = max(rs, key=lambda r: r["tree_margin"])
    b = np.array(best["x"]).reshape(1 + p + q, 3)
    b[:, 0] *= eps / np.abs(b[:, 0]).max() * np.abs(b[:, 1:]).max()
    return b

if __name__ == "__main__":
    p, q, eps = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    b = needle(p, q, eps)
    ev = evaluate(b)
    V = ev["Vc"]
    print("needle F", len(b), "S", ev["S"], "U", ev["U"], "worst %.4f" % ev["worst"], "x-extent", V[:, 0].min(), V[:, 0].max(), "yz radius", np.abs(V[:, 1:]).max())
