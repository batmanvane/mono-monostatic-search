"""CMA-ES restricted to the planes around the tip (and around the violated vertices/faces) of a nearly feasible body.
usage: tipsearch.py BODY.json OUTDIR [--workers 4] [--restarts 24] [--gens 4000] [--ntip 14]"""
import argparse
import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from popsearch import violation as _v0, violation_reg as _vr
violation = _vr if os.environ.get("REG_EDGE") or os.environ.get("REG_ANGLE") else _v0


def site_planes(ev, ntip):
    """planes through the ntip farthest vertices, plus planes of all violated vertices and faces"""
    Vc, trip = ev["Vc"], ev["comb"]["trip"]
    order = np.argsort(-np.sum(Vc * Vc, axis=1))
    ids = set()
    for k in order[:ntip]:
        ids.update(int(x) for x in trip[k])
    for k in ev["vk"][ev["t"][ev["vk"]] < 1e-6]:
        ids.update(int(x) for x in trip[k])
    for i in ev["fi"][ev["s"][ev["fi"]] < 1e-6]:
        ids.add(int(i))
    return sorted(ids)


def run(args):
    b0, sigma, gens, seed, outdir, ntip = args
    import cma
    from slp import evaluate, prune
    b = np.array(b0, float)
    ev = evaluate(b); b = ev["a"].copy(); ev = evaluate(b)
    F = len(b)
    ids = site_planes(ev, ntip)
    base = b.copy()
    x0 = base[ids].ravel()

    def body(x):
        bb = base.copy(); bb[ids] = np.asarray(x).reshape(-1, 3)
        return bb

    es = cma.CMAEvolutionStrategy(x0, sigma, {"popsize": max(24, 4 + int(3 * np.log(len(x0))) * 3), "verbose": -9, "seed": int(seed), "tolfun": 0, "tolx": 1e-14})
    best = (violation(b)[0], b.copy())
    t0 = time.time()
    for g in range(gens):
        X = es.ask()
        J = []
        for x in X:
            bb = body(x)
            v, e, _ = violation(bb)
            J.append(v)
            if v < best[0] and e is not None and len(prune(bb)) == F:
                best = (v, bb.copy())
        es.tell(X, J)
        if best[0] == 0.0:
            break
    ev = evaluate(best[1])
    ok = ev["ok"] and ev["S"] == 1 and ev["U"] == 1 and ev["worst"] > 0
    out = dict(seed=int(seed), sigma=sigma, nplanes=len(ids), best_violation=best[0], S=int(ev["S"]), U=int(ev["U"]),
               worst=float(ev["worst"]), F=len(best[1]), ok=bool(ok), gens=g + 1, seconds=time.time() - t0, b=best[1].tolist())
    json.dump(out, open(os.path.join(outdir, "tip_seed%d.json" % seed), "w"))
    if ok:
        json.dump(best[1].tolist(), open(os.path.join(outdir, "F%d_tip_seed%d.json" % (len(best[1]), seed)), "w"))
    return {k: v for k, v in out.items() if k != "b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--restarts", type=int, default=24)
    ap.add_argument("--gens", type=int, default=4000)
    ap.add_argument("--ntip", type=int, default=14)
    ap.add_argument("--sigmas", default="1e-6,3e-6,1e-5,3e-5")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    b = json.load(open(a.start))
    if isinstance(b, dict):
        b = b["b"]
    sig = [float(x) for x in a.sigmas.split(",")]
    jobs = [(b, sig[r % len(sig)], a.gens, 900 + r, a.out, a.ntip + 4 * (r // len(sig) % 3)) for r in range(a.restarts)]
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        for res in pool.imap_unordered(run, jobs):
            print(time.strftime("%H:%M:%S"), res, "  <<< SUCCESS" if res["ok"] else "", flush=True)


if __name__ == "__main__":
    main()
