"""CMA-ES search over the base-and-tip family (features.py), same two phases as cma_search.py.
usage (from mm/): python smooth/cma_feat.py --seed KEY|FILE.json [--phase feas|opt] [--pop 384] [--gens 900]
                  [--sigma 0.02] [--runs 2] [--out smooth/runs/NAME]
KEY is a key of smooth/seeds_features.json; FILE.json is a previous run of this script."""
import argparse
import json
import os
import sys
import time
import numpy as np
import cma
sys.path.insert(0, "smooth")
from features import FeatureEvaluator, NX
from cma_search import objective


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True)
    ap.add_argument("--phase", default="feas", choices=["feas", "opt"])
    ap.add_argument("--pop", type=int, default=384)
    ap.add_argument("--gens", type=int, default=900)
    ap.add_argument("--sigma", type=float, default=0.02)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--out", default="smooth/runs/feat")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    table = json.load(open("smooth/seeds_features.json"))
    s = table[a.seed] if a.seed in table else json.load(open(a.seed))
    E = FeatureEvaluator(level=5, L=8, tip=s["tip"])
    x0 = np.array(s["x"])
    stds = np.ones(E.dim)
    stds[-NX:] = [15.0, 10.0, 5.0, 5.0, 3.0]      # log a, theta0, base polar, base azimuth, log d
    best_all = None
    for run in range(a.runs):
        es = cma.CMAEvolutionStrategy(x0, a.sigma, {"popsize": a.pop, "verbose": -9, "seed": 2000 + run, "CMA_stds": list(stds)})
        t0 = time.time()
        best = None
        for g in range(a.gens):
            X = np.array(es.ask())
            r = E.evaluate_x(X)
            J = objective(r, a.phase)
            es.tell(list(X), list(J))
            i = int(np.argmin(J))
            if best is None or J[i] < best[0]:
                best = (float(J[i]), X[i].copy(), {k: float(v[i]) for k, v in r.items()})
            if g % 150 == 0 or g == a.gens - 1:
                b = best[2]
                c, aa, th0, m, d = E.split(best[1][None])
                print("run %d gen %4d %5.0fs | best J %7.3f proxy %7.1f min %d max %d sad %d conv %.1e pers %.1e ratio %.3f | tip a %.2f th0 %.2f base d %.2f | sigma %.4f" % (
                    run, g, time.time() - t0, best[0], b["proxy"], b["nmin"], b["nmax"], b["nsad"], b["conv"], b["pers"], b["hratio"], aa[0], th0[0], d[0], es.sigma), flush=True)
        json.dump(dict(J=best[0], info=best[2], x=best[1].tolist(), tip=E.tip, phase=a.phase, seed=a.seed), open(os.path.join(a.out, "run%d.json" % run), "w"))
        if best_all is None or best[0] < best_all[0]:
            best_all = best
    b = best_all[2]
    print("BEST J %.3f proxy %.1f min %d max %d sad %d conv %.1e ratio %.3f" % (best_all[0], b["proxy"], b["nmin"], b["nmax"], b["nsad"], b["conv"], b["hratio"]), flush=True)


if __name__ == "__main__":
    main()
