"""Fit smooth bodies exp(sum c_lm Y_lm) to the known polyhedra (radial function from their centroid) and evaluate them:
are the smoothed bodies mono-monostatic, convex, and what proxy value do they get?
usage (from mm/): python smooth/fit_known.py"""
import json
import sys
import numpy as np
sys.path.insert(0, "smooth")
sys.path.insert(0, ".")
from shapes import Evaluator
from slp import evaluate

BODIES = [("round 266", "runs/decim/F266.json"), ("long 124", "upstream/planes124_polish.json"),
          ("long 123", "runs/decim124/F123_boost1.json"), ("long 116", "upstream/planes116_polish.json")]


def radial(path, W):
    b = np.array(json.load(open(path)), float)
    ev = evaluate(b)
    a = ev["a"]
    h = 1 / np.linalg.norm(a, axis=1)
    n = a * h[:, None]
    dots = W @ n.T
    t = np.where(dots > 0, h[None, :] / np.maximum(dots, 1e-300), np.inf)
    return t.min(axis=1), len(b)


if __name__ == "__main__":
    test = Evaluator(level=5, L=0)
    C0 = np.zeros((1, 1))
    r = test(np.zeros((2, 1)))
    print("sphere, after the tie fix: nmin %d nmax %d nsad %d (Euler %d)" % (r["nmin"][0], r["nmax"][0], r["nsad"][0], r["nmin"][0] - r["nsad"][0] + r["nmax"][0]))
    print("%-10s %3s %4s | %8s %4s %4s %4s %9s %6s | %s" % ("body", "L", "F", "proxy", "min", "max", "sad", "conv", "ratio", "fit rms of ln r"))
    seeds = {}
    for L in (6, 8, 10, 12):
        E = Evaluator(level=5, L=L)
        rows = []
        for name, path in BODIES:
            rr, F = radial(path, E.W_np)
            c, *_ = np.linalg.lstsq(E.Y_np, np.log(rr), rcond=None)
            rms = float(np.sqrt(np.mean((E.Y_np @ c - np.log(rr)) ** 2)))
            rows.append((name, F, c, rms))
        res = E(np.array([c for _, _, c, _ in rows]))
        for i, (name, F, c, rms) in enumerate(rows):
            print("%-10s %3d %4d | %8.1f %4d %4d %4d %9.2e %6.3f | %.4f" % (name, L, F, res["proxy"][i], res["nmin"][i], res["nmax"][i], res["nsad"][i], res["conv"][i], res["hratio"][i], rms))
            seeds["%s L%d" % (name, L)] = c.tolist()
    json.dump(seeds, open("smooth/seeds.json", "w"))
