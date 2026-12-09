"""Smoke test of the evaluator on simple shapes and a timing of batched calls."""
import sys
import time
import numpy as np
sys.path.insert(0, "smooth")
from shapes import Evaluator

t = time.time()
E = Evaluator(level=5, L=8)
print("setup %.1fs N %d M %d K %d" % (time.time() - t, E.N, E.M, E.K))
C = np.zeros((4, E.K))
C[1, 6] = 0.3                      # prolate (Y20)
C[2, 6] = 0.3
C[2, 2] = 0.15                     # prolate and shifted along z (Y10)
C[3] = np.random.default_rng(1).normal(0, 0.05, E.K)
r = E(C)
for i in range(4):
    print(i, "proxy %.1f nmin %d nmax %d nsad %d conv %.2e ratio %.3f" % (
        r["proxy"][i], r["nmin"][i], r["nmax"][i], r["nsad"][i], r["conv"][i], r["hratio"][i]))
for B in (64, 256, 1024):
    Cb = np.random.default_rng(2).normal(0, 0.05, (B, E.K))
    E(Cb)
    t = time.time()
    E(Cb)
    print("batch %d: %.3f s per call" % (B, time.time() - t))
