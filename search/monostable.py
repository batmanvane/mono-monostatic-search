"""Weg 1, step 1: bodies with few faces and exactly one stable face (vertices ignored), from random starts, by CMA-ES on
the total violation of the face conditions (as Reshetov did for unistable polyhedra). Elongated random starts, since
monostable bodies are long.
usage: monostable.py OUTDIR [--F 30] [--runs 40] [--workers 20] [--gens 3000]"""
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


def face_violation(b):
    from slp import evaluate
    ev = evaluate(b)
    if not ev["ok"]:
        return 10.0 + (len(ev.get("redundant", [])) if "redundant" in ev else 5), None
    s = ev["s"][ev["fi"]]
    return float(np.maximum(M0 - s, 0).sum()), ev


def cone_body(F, rng):
    """planes tangent to a long cone with a flat base: base plane at z = 0 (normal -z), tip at z = L"""
    L = rng.uniform(2.0, 5.0); r = rng.uniform(0.4, 1.0)
    phi = rng.uniform(0, 2 * np.pi, F - 1)
    tilt = np.arctan2(r, L) * rng.uniform(0.8, 1.2, F - 1)
    n = np.stack([np.cos(phi) * np.cos(tilt), np.sin(phi) * np.cos(tilt), np.sin(tilt)], axis=1)
    c = np.array([0.0, 0.0, L / 4])                      # roughly the centroid of a cone
    tip = np.array([0.0, 0.0, L])
    h = (tip - c) @ n.T * rng.uniform(0.9, 1.0, F - 1)   # planes through (or near) the tip
    h = np.maximum(h, 0.05)
    nb = np.array([[0.0, 0.0, -1.0]]); hb = np.array([L / 4 * rng.uniform(0.8, 1.0)])
    N = np.vstack([n, nb]); H = np.concatenate([h, hb])
    return N / H[:, None]


def random_body(F, rng):
    n = rng.normal(size=(F, 3)); n /= np.linalg.norm(n, axis=1, keepdims=True)
    scale = np.array([1.0, rng.uniform(0.1, 0.5), rng.uniform(0.02, 0.2)])     # long flat blades, as in Reshetov's bodies
    n = n / scale; n /= np.linalg.norm(n, axis=1, keepdims=True)
    h = np.abs(n @ (scale * 1.0)) * rng.uniform(0.6, 1.0, F) + 0.05            # support of an ellipsoid-ish body
    return n / h[:, None]


FULL = False


def run(args):
    F, gens, seed, outdir = args[:4]
    shape = args[4] if len(args) > 4 else "blade"
    full = args[5] if len(args) > 5 else False
    import cma
    from slp import evaluate, prune
    rng = np.random.default_rng(seed)
    for _ in range(50):
        b = prune(cone_body(F, rng) if shape == "cone" else random_body(F, rng))
        if b is not None and len(b) >= F - 2 and evaluate(b)["ok"]:
            break
    F1 = len(b)
    es = cma.CMAEvolutionStrategy(b.ravel(), 0.05, {"popsize": 48, "verbose": -9, "seed": int(seed), "tolfun": 0, "tolx": 1e-12})
    best = (1e9, b.copy())
    t0 = time.time()
    for g in range(gens):
        X = es.ask()
        J = []
        for x in X:
            bb = np.asarray(x).reshape(-1, 3)
            if full:
                from popsearch import violation
                v, e, _ = violation(bb)
            else:
                v, e = face_violation(bb)
            J.append(v)
            if v < best[0] and e is not None:
                best = (v, bb.copy())
        es.tell(X, J)
        if best[0] == 0.0:
            break
    ev = evaluate(best[1])
    out = dict(seed=int(seed), F=len(best[1]), S=int(ev["S"]) if ev["ok"] else None, U=int(ev["U"]) if ev["ok"] else None,
               violation=best[0], gens=g + 1, seconds=time.time() - t0, b=best[1].tolist())
    out["shape"], out["full"] = shape, full
    if ev["ok"]:
        out["worst"] = float(ev["worst"])
    json.dump(out, open(os.path.join(outdir, "mono_F%d_seed%d.json" % (F, seed)), "w"))
    return {k: v for k, v in out.items() if k != "b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--F", type=int, default=30)
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--gens", type=int, default=3000)
    ap.add_argument("--shape", default="blade", choices=["blade", "cone"])
    ap.add_argument("--full", action="store_true", help="objective with faces and vertices (mono-monostatic)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(a.F, a.gens, 7000 + a.F * 100 + r + (500 if a.full else 0), a.out, a.shape, a.full) for r in range(a.runs)]
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        for res in pool.imap_unordered(run, jobs):
            print(time.strftime("%H:%M:%S"), res, flush=True)


if __name__ == "__main__":
    main()
