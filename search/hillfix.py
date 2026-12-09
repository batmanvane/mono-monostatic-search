"""Remove the flat hill (two extra unstable vertices at the ends of a tiny edge) of nearly feasible bodies by one extra
plane, tilted towards the tip, then a local CMA-ES over the planes around it.
usage: hillfix.py OUTDIR BODY.json [BODY.json ...] [--workers 12] [--gens 2500]"""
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


def hill(ev):
    t = ev["t"]
    ks = [int(k) for k in range(len(t)) if t[k] < 0 and k != ev["apex"]]
    return ks


def job(args):
    path, gamma, depth, gens, seed, outdir = args[:6]
    mode = args[6] if len(args) > 6 else "cut"
    import cma
    from slp import evaluate, prune
    d = json.load(open(path))
    b = np.array(d["b"] if isinstance(d, dict) else d, float)
    ev = evaluate(b); b = ev["a"].copy(); ev = evaluate(b)
    F0 = len(b)
    ks = hill(ev)
    if not ks:
        return path, gamma, depth, None, "no hill"
    V = ev["Vc"]
    if mode == "drop":
        trip0 = ev["comb"]["trip"]
        hp = sorted(set(int(x) for k in ks for x in trip0[k]))
        if gamma >= len(hp):
            return path, gamma, depth, None, "no such plane"
        nb = prune(np.delete(b, hp[gamma], axis=0))
        if nb is None:
            return path, gamma, depth, None, "prune failed"
        ev1 = evaluate(nb)
        if not ev1["ok"]:
            return path, gamma, depth, None, "invalid"
        nb = ev1["a"].copy(); ev1 = evaluate(nb)
        trip = ev1["comb"]["trip"]
        ids = set()
        Vn = ev1["Vc"]
        cdir = V[ks].mean(axis=0)
        near = np.argsort(np.linalg.norm(Vn - cdir, axis=1))[:10]
        for k in near:
            ids.update(int(x) for x in trip[k])
        for k in ev1["vk"][ev1["t"][ev1["vk"]] < 1e-6]:
            ids.update(int(x) for x in trip[k])
        for i in ev1["fi"][ev1["s"][ev1["fi"]] < 1e-6]:
            ids.add(int(i))
        return _optimise(path, gamma, depth, gens, seed, outdir, nb, sorted(ids), "drop")
    c = V[ks].mean(axis=0)
    u = c / np.linalg.norm(c)
    ap = V[ev["apex"]] / np.linalg.norm(V[ev["apex"]])
    w = ap - (ap @ u) * u
    w = w / (np.linalg.norm(w) + 1e-30)
    n = np.cos(np.radians(gamma)) * u + np.sin(np.radians(gamma)) * w        # tilted towards the tip
    hcut = min(V[k] @ n for k in ks) * (1 - depth)
    nb = prune(np.vstack([b, (n / hcut)[None]]))
    if nb is None:
        return path, gamma, depth, None, "prune failed"
    ev1 = evaluate(nb)
    if not ev1["ok"]:
        return path, gamma, depth, None, "invalid"
    nb = ev1["a"].copy(); ev1 = evaluate(nb)
    # planes to optimise: the new one, the planes through the hill vertices, and their neighbours
    trip = ev1["comb"]["trip"]
    ids = {len(nb) - 1}
    for k in range(len(trip)):
        if len(nb) - 1 in trip[k]:
            ids.update(int(x) for x in trip[k])
    for k in hill(ev1):
        ids.update(int(x) for x in trip[k])
    for k in ev1["vk"][ev1["t"][ev1["vk"]] < 1e-6]:
        ids.update(int(x) for x in trip[k])
    for i in ev1["fi"][ev1["s"][ev1["fi"]] < 1e-6]:
        ids.add(int(i))
    return _optimise(path, gamma, depth, gens, seed, outdir, nb, sorted(ids), "cut")


def _optimise(path, gamma, depth, gens, seed, outdir, nb, ids, mode):
    import cma
    from slp import evaluate, prune
    base = nb.copy()

    def body(x):
        bb = base.copy(); bb[ids] = np.asarray(x).reshape(-1, 3)
        return bb

    v0, _, _ = violation(nb)
    best = (v0, nb.copy())
    es = cma.CMAEvolutionStrategy(base[ids].ravel(), 3e-5, {"popsize": 32, "verbose": -9, "seed": seed, "tolfun": 0, "tolx": 1e-14})
    for g in range(gens):
        X = es.ask()
        J = []
        for x in X:
            bb = body(x)
            v, e, _ = violation(bb)
            J.append(v)
            if v < best[0] and e is not None:
                best = (v, bb.copy())
        es.tell(X, J)
        if best[0] == 0.0:
            break
    bb = prune(best[1])
    e = evaluate(bb)
    ok = e["ok"] and e["S"] == 1 and e["U"] == 1 and e["worst"] > 0
    tag = mode + "_%s_g%d_d%.0e" % (os.path.basename(os.path.dirname(path)) + "_" + os.path.basename(path)[:-5], gamma, depth)
    if ok:
        json.dump(bb.tolist(), open(os.path.join(outdir, "F%d_%s.json" % (len(bb), tag)), "w"))
    return path, gamma, depth, (len(bb), int(e["S"]), int(e["U"]), float(e["worst"]), best[0], v0), "ok" if ok else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("bodies", nargs="+")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--gens", type=int, default=2500)
    ap.add_argument("--mode", default="cut", choices=["cut", "drop"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    s = 0
    for p in a.bodies:
        if a.mode == "drop":
            for gamma in range(4):            # each of the (up to four) planes through the hill vertices
                for rep_ in range(2):
                    jobs.append((p, gamma, 0.0, a.gens, 4000 + s, a.out, "drop")); s += 1
            continue
        for gamma in (0, 10, 25, 45, 70):
            for depth in (1e-5, 1e-3):
                jobs.append((p, gamma, depth, a.gens, 3000 + s, a.out)); s += 1
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        for path, gamma, depth, res, msg in pool.imap_unordered(job, jobs):
            print(time.strftime("%H:%M:%S"), path.split("night/")[-1], "tilt %2d depth %.0e" % (gamma, depth), "->", res, msg, flush=True)


if __name__ == "__main__":
    main()
