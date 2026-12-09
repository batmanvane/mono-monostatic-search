"""Weg 1, step 2: grow a monostable body (one stable face, several unstable vertices) until only one unstable vertex is
left. Repeatedly: pick an extra unstable vertex, cut it off with a plane tilted towards the highest vertex, and repair
locally (CMA-ES over the planes around the cut and around all violated vertices/faces) on the total violation.
usage: grow.py OUTDIR BODY.json [BODY.json ...] [--workers 20] [--maxadd 40]"""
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
from popsearch import violation


def free_unstable(ev):
    V = ev["Vc"]
    W = V @ V.T; ww = np.diag(W).copy(); T = W / ww[:, None]; np.fill_diagonal(T, -np.inf)
    tf = T.max(axis=1) - 1
    apex = int(np.argmax(ww))
    return [int(k) for k in range(len(V)) if tf[k] < 0 and k != apex], apex


def local_cma(b, ids, gens, seed, sigma=1e-3):
    import cma
    base = b.copy()

    def body(x):
        bb = base.copy(); bb[ids] = np.asarray(x).reshape(-1, 3)
        return bb

    best = (violation(b)[0], b.copy())
    es = cma.CMAEvolutionStrategy(base[ids].ravel(), sigma, {"popsize": 32, "verbose": -9, "seed": int(seed), "tolfun": 0, "tolx": 1e-14})
    for g in range(gens):
        X = es.ask(); J = []
        for x in X:
            bb = body(x); v, e, _ = violation(bb); J.append(v)
            if v < best[0] and e is not None:
                best = (v, bb.copy())
        es.tell(X, J)
        if best[0] == 0.0:
            break
    return best


def grow(args):
    path, seed, maxadd, outdir = args
    from slp import evaluate, prune
    rng = np.random.default_rng(seed)
    d = json.load(open(path))
    b = np.array(d["b"] if isinstance(d, dict) else d, float)
    ev = evaluate(b); b = ev["a"].copy(); ev = evaluate(b)
    log = ["start F%d S%d U%d" % (len(b), ev["S"], ev["U"])]
    for step in range(maxadd):
        if ev["S"] == 1 and ev["U"] == 1 and ev["worst"] > 0:
            json.dump(b.tolist(), open(os.path.join(outdir, "F%d_grow_%s_seed%d.json" % (len(b), os.path.basename(path)[:-5], seed)), "w"))
            return path, seed, len(b), "SUCCESS", log
        extra, apex = free_unstable(ev)
        V = ev["Vc"]
        if extra:
            k = extra[rng.integers(len(extra))]
            u = V[k] / np.linalg.norm(V[k]); ap = V[apex] / np.linalg.norm(V[apex])
            w = ap - (ap @ u) * u; w /= (np.linalg.norm(w) + 1e-30)
            g = np.radians(rng.uniform(10, 60))
            n = np.cos(g) * u + np.sin(g) * w
            hcut = (V[k] @ n) * (1 - 10 ** rng.uniform(-3, -1.5))
            nb = prune(np.vstack([b, (n / hcut)[None]]))
        else:
            nb = b.copy()
        if nb is None or not evaluate(nb)["ok"]:
            log.append("cut failed"); continue
        e1 = evaluate(nb); nb = e1["a"].copy(); e1 = evaluate(nb)
        trip = e1["comb"]["trip"]
        ids = {len(nb) - 1} if extra else set()
        for kk in range(len(trip)):
            if (len(nb) - 1) in trip[kk] and extra:
                ids.update(int(x) for x in trip[kk])
        ex1, _ = free_unstable(e1)
        for kk in ex1:
            ids.update(int(x) for x in trip[kk])
        for i in e1["fi"][e1["s"][e1["fi"]] < 1e-6]:
            ids.add(int(i))
        ids = sorted(ids)
        v, bb = local_cma(nb, ids, 600, seed + step, sigma=10 ** rng.uniform(-4, -2.5))
        bb = prune(bb)
        e2 = evaluate(bb)
        if not e2["ok"]:
            log.append("repair invalid"); continue
        ex2, _ = free_unstable(e2)
        # accept if one stable face and not more extra unstable vertices than before
        if e2["S"] == 1 and len(ex2) <= len(extra):
            b, ev = bb, e2
        log.append("add%d F%d S%d U%d v%.1e" % (step, len(b), ev["S"], ev["U"], v))
    return path, seed, len(b), "S%d U%d" % (ev["S"], ev["U"]), log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("bodies", nargs="+")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--maxadd", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(p, 8000 + 17 * i + s, a.maxadd, a.out) for i, p in enumerate(a.bodies) for s in range(a.seeds)]
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        for path, seed, F, msg, log in pool.imap_unordered(grow, jobs):
            print(time.strftime("%H:%M:%S"), os.path.basename(path), seed, "F", F, msg, "|", " ; ".join(log[-5:]), flush=True)


if __name__ == "__main__":
    main()
