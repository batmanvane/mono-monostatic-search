"""Smooth mono-monostatic seeds: Sloan's family r^4 = 1 + A sin(phi) cos(theta - k phi) (phi polar, theta azimuth),
fitted with spherical harmonics, evaluated with the GPU evaluator. usage (from mm/): python smooth/sloan.py"""
import json
import sys
import numpy as np
sys.path.insert(0, "smooth")
from shapes import Evaluator

out = {}
for L in (8, 12, 16):
    E = Evaluator(level=5, L=L)
    W = E.W_np
    phi = np.arccos(np.clip(W[:, 2], -1, 1))
    th = np.arctan2(W[:, 1], W[:, 0])
    rows = []
    for A in (0.08, 0.12, 0.2, 0.3):
        for k in (3, 5):
            lr = 0.25 * np.log(1 + A * np.sin(phi) * np.cos(th - k * phi))
            c, *_ = np.linalg.lstsq(E.Y_np, lr, rcond=None)
            rms = float(np.sqrt(np.mean((E.Y_np @ c - lr) ** 2)))
            rows.append((A, k, c, rms))
    res = E(np.array([c for *_, c, _ in [(a, k, c, r) for a, k, c, r in rows]]))
    for i, (A, k, c, rms) in enumerate(rows):
        print("L %2d A %.2f k %d | proxy %8.1f min %3d max %3d sad %3d conv %.2e ratio %.3f | rms %.1e" % (
            L, A, k, res["proxy"][i], res["nmin"][i], res["nmax"][i], res["nsad"][i], res["conv"][i], res["hratio"][i], rms))
        out["sloan A%.2f k%d L%d" % (A, k, L)] = c.tolist()
json.dump(out, open("smooth/seeds_sloan.json", "w"))
