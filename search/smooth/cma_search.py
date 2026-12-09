"""Global search over smooth bodies with CMA-ES, evaluated in batches on the GPU.
Objective (smaller is better):
  ln(proxy) + (number of extra equilibria) + 20 * (persistence of extra minima/maxima) + 200 * convexity violation
usage (from mm/): python smooth/cma_search.py --L 8 [--sym] [--seed NAME|prolate|random] [--pop 512] [--gens 400]
                  [--sigma 0.03] [--runs 4] [--out smooth/runs/NAME]"""
import argparse
import json
import os
import sys
import time
import numpy as np
import cma
sys.path.insert(0, "smooth")
from shapes import Evaluator


def objective(r, phase="feas"):
    extra = (r["nmin"] - 1) + (r["nmax"] - 1) + r["nsad"]
    lp = np.log(np.maximum(r["proxy"], 1e-9))
    if phase == "feas":      # find one valley and one hill; the proxy only breaks ties
        return 0.1 * lp + 1.0 * extra + 50.0 * r["pers"] + 200.0 * r["conv"]
    # phase "opt": lower the proxy, but never leave the mono-monostatic convex set
    bad = (extra > 0) | (r["conv"] > 1e-4)
    return lp + np.where(bad, 100.0 + 10.0 * extra + 50.0 * r["pers"], 0.0) + 200.0 * r["conv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--sym", action="store_true", help="mirror symmetry y -> -y (only m >= 0 terms)")
    ap.add_argument("--seed", default="prolate")
    ap.add_argument("--pop", type=int, default=512)
    ap.add_argument("--gens", type=int, default=400)
    ap.add_argument("--sigma", type=float, default=0.03)
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--out", default="smooth/runs/cma")
    ap.add_argument("--phase", default="feas", choices=["feas", "opt"])
    ap.add_argument("--init", default=None, help="start from the c of a previous run json")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    E = Evaluator(level=5, L=a.L)
    free = [i for i, (l, m) in enumerate(E.lm) if l >= 1 and (m >= 0 or not a.sym)]
    rng = np.random.default_rng(12345)
    seeds = {}
    for f in ("smooth/seeds.json", "smooth/seeds_sloan.json"):
        if os.path.exists(f):
            seeds.update(json.load(open(f)))

    def x0_for(run):
        c = np.zeros(E.K)
        if a.init:
            s = np.array(json.load(open(a.init))["c"])
            c[:min(len(s), E.K)] = s[:min(len(s), E.K)]
        elif a.seed == "prolate":
            c[E.lm.index((2, 0))] = 0.25
            c[E.lm.index((1, 0))] = 0.10
        elif a.seed == "random":
            c[free] = rng.normal(0, 0.08, len(free))
        else:
            s = np.array(seeds[a.seed])
            n = min(len(s), E.K)
            c[:n] = s[:n]
        c[free] += rng.normal(0, 0.01, len(free)) * (run > 0)
        return c

    def full(x):
        c = np.zeros((len(x), E.K))
        c[:, free] = x
        return c

    best_all = None
    for run in range(a.runs):
        c0 = x0_for(run)
        es = cma.CMAEvolutionStrategy(c0[free], a.sigma, {"popsize": a.pop, "verbose": -9, "seed": 1000 + run})
        t0 = time.time()
        best = None
        for g in range(a.gens):
            X = np.array(es.ask())
            r = E(full(X))
            J = objective(r, a.phase)
            es.tell(list(X), list(J))
            i = int(np.argmin(J))
            if best is None or J[i] < best[0]:
                best = (float(J[i]), X[i].copy(), {k: float(v[i]) for k, v in r.items()})
            if g % 50 == 0 or g == a.gens - 1:
                b = best[2]
                print("run %d gen %4d %5.0fs | best J %7.3f proxy %7.1f min %d max %d sad %d conv %.1e pers %.1e ratio %.3f | sigma %.3f" % (
                    run, g, time.time() - t0, best[0], b["proxy"], b["nmin"], b["nmax"], b["nsad"], b["conv"], b["pers"], b["hratio"], es.sigma), flush=True)
        c = full(best[1][None])[0]
        json.dump(dict(J=best[0], info=best[2], c=c.tolist(), L=a.L, sym=a.sym, seed=a.seed, phase=a.phase, init=a.init), open(os.path.join(a.out, "run%d.json" % run), "w"))
        if best_all is None or best[0] < best_all[0]:
            best_all = best
    b = best_all[2]
    print("BEST J %.3f proxy %.1f min %d max %d sad %d conv %.1e ratio %.3f" % (best_all[0], b["proxy"], b["nmin"], b["nmax"], b["nsad"], b["conv"], b["hratio"]))


if __name__ == "__main__":
    main()
