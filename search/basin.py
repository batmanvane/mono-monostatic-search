"""Basin hopping over polyhedra: random structural moves, each followed by the joint repair (joint.refine), accepted by
a Metropolis rule on log(total violation). Many independent chains in parallel.
Moves:  jiggle  - perturb all planes (scale sigma)
        local   - perturb the planes around the worst face or vertex strongly
        swap    - remove a random plane and cut off the worst vertex with a new one (face count unchanged)
        drop    - remove a random plane (try to go lower)
usage: basin.py BODY.json OUTDIR [--chains 20] [--steps 200] [--target F]"""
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
M0 = 1e-6


def score(b):
    from slp import evaluate
    ev = evaluate(b)
    if not ev["ok"]:
        return 1e3, None
    s = ev["s"][ev["fi"]]; t = ev["t"][ev["vk"]]
    v = float(np.maximum(M0 - s, 0).sum() + np.maximum(M0 - t, 0).sum())
    return v, ev


def worst_sites(ev):
    s = ev["s"]; t = ev["t"]
    fi, vk = ev["fi"], ev["vk"]
    f = int(fi[np.argmin(s[fi])]); v = int(vk[np.argmin(t[vk])])
    return f, v, float(s[f]), float(t[v])


def move(b, ev, rng, target):
    from slp import prune
    kind = rng.choice(["jiggle", "local", "swap", "drop"], p=[0.3, 0.35, 0.25, 0.1] if len(b) > target else [0.35, 0.4, 0.25, 0.0])
    a = ev["a"].copy()
    if kind == "jiggle":
        nb = a + rng.normal(0, 10 ** rng.uniform(-4, -2.3), a.shape) * np.linalg.norm(a, axis=1, keepdims=True)
    elif kind == "local":
        f, v, sf, tv = worst_sites(ev)
        trip = ev["comb"]["trip"]
        if sf < tv:
            ids = set([f]); [ids.update(int(x) for x in t) for t in trip if f in t]
        else:
            ids = set(int(x) for x in trip[v])
            for t in trip:
                if len(set(int(x) for x in t) & ids) >= 2:
                    ids.update(int(x) for x in t)
        nb = a.copy()
        sc = 10 ** rng.uniform(-3.3, -1.8)
        for i in ids:
            nb[i] += rng.normal(0, sc, 3) * np.linalg.norm(a[i])
    elif kind == "swap":
        f, v, sf, tv = worst_sites(ev)
        V = ev["Vc"][v]
        new = V / (V @ V) / (1 - 10 ** rng.uniform(-3, -1.5))
        drop = rng.integers(len(a))
        while drop == ev["root"]:
            drop = rng.integers(len(a))
        nb = np.vstack([np.delete(a, drop, axis=0), new[None]])
    else:
        drop = rng.integers(len(a))
        while drop == ev["root"]:
            drop = rng.integers(len(a))
        nb = np.delete(a, drop, axis=0)
    return prune(nb), kind


def chain(args):
    b0, remove, steps, seed, outdir, target, F0 = args
    from slp import evaluate, prune, slp
    from joint import refine
    rng = np.random.default_rng(seed)
    b = prune(np.delete(np.array(b0, float), remove, axis=0))
    b, ev, _ = refine(b, blocks=15)
    cur, ev = score(b)
    best = (cur, b.copy(), len(b))
    T = 0.5
    log = []
    t0 = time.time()
    for st in range(steps):
        if ev is None:
            break
        nb, kind = move(b, ev, rng, target)
        if nb is None:
            continue
        nb, nev, _ = refine(nb, blocks=10)
        if nb is None:
            continue
        val, nev = score(nb)
        if nev is None:
            continue
        if val == 0.0 and nev["S"] == 1 and nev["U"] == 1 and len(nb) < F0:
            bb, _, evp = slp(nb, iters=200, verbose=False)
            json.dump(bb.tolist(), open(os.path.join(outdir, "F%d_seed%d_step%d.json" % (len(bb), seed, st)), "w"))
            log.append("SUCCESS F%d at step %d (%s), worst after polish %.2e" % (len(bb), st, kind, evp["worst"]))
            return seed, len(bb), 0.0, log, time.time() - t0
        if len(nb) < target:            # lost planes on the way: not acceptable unless it was a success (above)
            continue
        acc = np.log(val + 1e-12) - np.log(cur + 1e-12) < T * -np.log(rng.uniform())
        if acc:
            b, ev, cur = nb, nev, val
            if cur < best[0]:
                best = (cur, b.copy(), len(b))
        if st % 20 == 0:
            log.append("step %d F%d viol %.2e S%d U%d (%s)" % (st, len(b), cur, ev["S"], ev["U"], kind))
        T = max(0.05, T * 0.995)
    json.dump(best[1].tolist(), open(os.path.join(outdir, "best_seed%d.json" % seed), "w"))
    return seed, best[2], best[0], log, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start"); ap.add_argument("out")
    ap.add_argument("--chains", type=int, default=20)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--target", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from slp import evaluate
    b = np.array(json.load(open(a.start)), float)
    ev = evaluate(b); b = ev["a"].copy()
    F0 = len(b); target = a.target or F0 - 1
    rng = np.random.default_rng(11)
    jobs = []
    for c in range(a.chains):
        rem = int(rng.choice([i for i in range(F0) if i != ev["root"]]))
        jobs.append((b.tolist(), rem, a.steps, 500 + c, a.out, target, F0))
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        for seed, F, viol, log, sec in pool.imap_unordered(chain, jobs):
            print(time.strftime("%H:%M:%S"), "chain %d: F %d best violation %.3e (%.0fs)" % (seed, F, viol, sec), "|", " ; ".join(log[-4:]), flush=True)


if __name__ == "__main__":
    main()
