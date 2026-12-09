"""Remove a face from the FEASIBLE side: push its plane outwards step by step while every margin stays >= eps
(sequential LP: maximise the outward move of plane k subject to linearised margins >= eps and a trust region; a step
is accepted only if the true body is still mono-monostatic with all margins >= eps). When the plane becomes redundant
the body has one face less and is still valid. Faces whose push stalls cannot be removed this way.
usage: pushout.py BODY.json OUTDIR [--workers 20] [--faces all|k1,k2] [--eps 1e-7] [--iters 3000]"""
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


def push(b, k, eps=1e-7, iters=3000, delta=1e-5, delta_max=2e-3, max_seconds=600):
    from scipy.optimize import linprog
    import jax.numpy as jnp
    from slp import evaluate, prune, _margins_jit, _jac_jit
    b = np.array(b, float)
    ev = evaluate(b)
    F0 = len(b)
    key = b[k] / np.linalg.norm(b[k])                    # follow plane k by its normal direction
    hist = []
    t_start = time.time()
    for it in range(iters):
        if time.time() - t_start > max_seconds:
            return b, ev, it, "time limit"
        # locate plane k (indices can shift after pruning)
        n = b / np.linalg.norm(b, axis=1, keepdims=True)
        k = int(np.argmax(n @ key))
        if n[k] @ key < 0.999:
            break
        comb = ev["comb"]
        args = (comb["trip"], comb["simp"], comb["sgn"], ev["fi"], ev["fp"], ev["vk"], ev["vq"])
        x = jnp.asarray(b.ravel())
        c = np.asarray(_margins_jit(x, *args))
        J = np.asarray(_jac_jit(x, *args))
        nvar = b.size
        u = b[k] / np.linalg.norm(b[k])
        cost = np.zeros(nvar); cost[3 * k:3 * k + 3] = u   # minimise u . d_k  = shrink |b_k| = move plane outwards
        act = c < 0.05
        moved = False
        tries = 0
        while delta > 1e-12 and tries < 25:
            tries += 1
            res = linprog(cost, A_ub=-J[act], b_ub=c[act] - eps, bounds=[(-delta, delta)] * nvar, method="highs", options={"time_limit": 5.0})
            if res.status != 0:
                delta *= 0.5; continue
            bn = b + res.x.reshape(-1, 3)
            bp = prune(bn)
            if bp is None:
                delta *= 0.5; continue
            e2 = evaluate(bp)
            if not e2["ok"] or e2["S"] != 1 or e2["U"] != 1 or e2["worst"] < eps * 0.5:
                delta *= 0.5; continue
            if len(bp) < len(b):                          # plane k became redundant: done
                return bp, e2, it, "REMOVED"
            b, ev = bp, e2
            delta = min(delta * 1.5, delta_max)
            moved = True
            break
        if not moved:
            return b, ev, it, "stalled"
        if it % 50 == 0:
            hist.append((it, float(np.linalg.norm(b[k])), float(ev["worst"])))
    return b, ev, iters, "iterations exhausted"


def job(args):
    path, k, eps, iters, outdir = args
    from slp import evaluate
    b = np.array(json.load(open(path)), float)
    ev = evaluate(b); b = ev["a"].copy()
    t0 = time.time()
    bb, ev2, it, msg = push(b, k, eps=eps, iters=iters, max_seconds=420)
    if msg == "REMOVED":
        json.dump(bb.tolist(), open(os.path.join(outdir, "F%d_push_face%d.json" % (len(bb), k)), "w"))
    return k, msg, it, len(bb), float(ev2["worst"]) if ev2 is not None else None, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("body"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--faces", default="all")
    ap.add_argument("--eps", type=float, default=1e-7)
    ap.add_argument("--iters", type=int, default=3000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from slp import evaluate
    b = np.array(json.load(open(a.body)), float)
    ev = evaluate(b)
    faces = [i for i in range(len(b)) if i != ev["root"]] if a.faces == "all" else [int(x) for x in a.faces.split(",")]
    jobs = [(a.body, k, a.eps, a.iters, a.out) for k in faces]
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        for k, msg, it, F, w, sec in pool.imap_unordered(job, jobs):
            print(time.strftime("%H:%M:%S"), "face %3d: %-20s after %4d steps, F %d, worst %s, %.0fs" % (k, msg, it, F, "%.2e" % w if w is not None else None, sec),
                  "  <<<" if msg == "REMOVED" else "", flush=True)


if __name__ == "__main__":
    main()
