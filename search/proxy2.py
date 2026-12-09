"""Robust version of the tilt measure: clipped integrals and quantiles of the tilt angle beta (degrees)."""
import json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.spatial import ConvexHull
from slp import evaluate
from proxy import fib
U = fib(200000); dO = 4 * np.pi / len(U)
print("%-24s %4s  %s | %s | %s" % ("body", "F", "face side: beta quantiles 5/25/50 %, clipped M (b0=2,5,10 deg)", "vertex side: same", "F/Mclip5f  V/Mclip5v"))
for path in sys.argv[1:]:
    b = np.array(json.load(open(path)), float); ev = evaluate(b)
    a, V = ev["a"], ev["Vc"]; L = ConvexHull(V).volume ** (1 / 3); V = V / L; a = a * L
    h = 1 / np.linalg.norm(a, axis=1); n = a * h[:, None]
    Vu = np.unique(np.round(V, 12), axis=0); apex_i = int(np.argmin(np.linalg.norm(Vu - V[ev["apex"]], axis=1)))
    k = np.argmax(U @ Vu.T, axis=1); X = Vu[k]
    bf = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", U, X) / np.linalg.norm(X, axis=1), -1, 1)))[k != apex_i]
    t = np.where(U @ n.T > 0, h[None, :] / np.maximum(U @ n.T, 1e-300), np.inf); j = np.argmin(t, axis=1)
    bv = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", U, n[j]), -1, 1)))[j != ev["root"]]
    def M(beta, b0):
        return float(np.sum(1 / np.tan(np.radians(np.maximum(beta, b0))) ** 2) * dO)
    qf = np.percentile(bf, [5, 25, 50]); qv = np.percentile(bv, [5, 25, 50])
    Mf = [M(bf, x) for x in (2, 5, 10)]; Mv = [M(bv, x) for x in (2, 5, 10)]
    print("%-24s %4d  %5.1f %5.1f %5.1f  %7.0f %6.0f %5.0f | %5.1f %5.1f %5.1f  %7.0f %6.0f %5.0f | %6.3f %6.3f" % (
        path.split("/")[-1][:24], len(b), *qf, *Mf, *qv, *Mv, len(b) / Mf[1], len(Vu) / Mv[1]))
