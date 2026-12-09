"""Weg B: merge two neighbouring faces from the FEASIBLE side. Turn plane j towards plane i step by step (sequential
LP: minimise the linearised distance |b_i - b_j| subject to all margins >= eps and a trust region; a step is accepted
only if the body stays mono-monostatic with all margins >= eps/2). When the two planes coincide, plane j is dropped.
usage: merge.py BODY.json OUTDIR [--workers 20] [--eps 1e-7] [--max-seconds 300]"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rrdwait import yield_to_rrd


def face_pairs(trip):
    cnt = {}
    for t in trip:
        s = sorted(int(x) for x in t)
        for e in ((s[0], s[1]), (s[0], s[2]), (s[1], s[2])):
            cnt[e] = cnt.get(e, 0) + 1
    return sorted(e for e, c in cnt.items() if c >= 2)


def merge(b, i, j, eps=1e-7, max_seconds=300, delta=1e-5, delta_max=2e-3):
    from scipy.optimize import linprog
    import jax.numpy as jnp
    from slp import evaluate, prune, _margins_jit, _jac_jit, slp
    ev = evaluate(b)
    ki, kj = b[i] / np.linalg.norm(b[i]), b[j] / np.linalg.norm(b[j])
    t0 = time.time(); it = 0
    while time.time() - t0 < max_seconds:
        it += 1
        n = b / np.linalg.norm(b, axis=1, keepdims=True)
        i = int(np.argmax(n @ ki)); j = int(np.argmax(n @ kj))
        if i == j:
            break
        gap = np.linalg.norm(b[i] - b[j]) / np.linalg.norm(b[i])
        if gap < 1e-4:
            bb = prune(np.delete(b, j, axis=0))
            if bb is not None:
                bb, _, e2 = slp(bb, iters=200, verbose=False)
                if e2["S"] == 1 and e2["U"] == 1 and e2["worst"] > 0:
                    return bb, e2, it, "MERGED"
            return b, ev, it, "merge failed at the end"
        comb = ev["comb"]
        args = (comb["trip"], comb["simp"], comb["sgn"], ev["fi"], ev["fp"], ev["vk"], ev["vq"])
        x = jnp.asarray(b.ravel())
        c = np.asarray(_margins_jit(x, *args)); J = np.asarray(_jac_jit(x, *args))
        g = b[i] - b[j]
        cost = np.zeros(b.size); cost[3 * i:3 * i + 3] = g; cost[3 * j:3 * j + 3] = -g
        act = c < 0.05
        moved = False; tries = 0
        while delta > 1e-12 and tries < 25:
            tries += 1
            res = linprog(cost, A_ub=-J[act], b_ub=c[act] - eps, bounds=[(-delta, delta)] * b.size, method="highs", options={"time_limit": 5.0})
            if res.status != 0:
                delta *= 0.5; continue
            bp = prune(b + res.x.reshape(-1, 3))
            if bp is None or len(bp) != len(b):
                delta *= 0.5; continue
            e2 = evaluate(bp)
            if not e2["ok"] or e2["S"] != 1 or e2["U"] != 1 or e2["worst"] < eps * 0.5:
                delta *= 0.5; continue
            if np.linalg.norm(bp[i] - bp[j]) >= np.linalg.norm(b[i] - b[j]):
                delta *= 0.5; continue
            b, ev = bp, e2; delta = min(delta * 1.5, delta_max); moved = True
            break
        if not moved:
            return b, ev, it, "stalled gap %.2e" % gap
    return b, ev, it, "time limit"


def job(args):
    path, i, j, eps, maxs, outdir = args
    yield_to_rrd()
    from slp import evaluate
    b = np.array(json.load(open(path)), float); ev = evaluate(b); b = ev["a"].copy()
    bb, e2, it, msg = merge(b, i, j, eps=eps, max_seconds=maxs)
    if msg == "MERGED":
        json.dump(bb.tolist(), open(os.path.join(outdir, "F%d_merge_%d_%d.json" % (len(bb), i, j)), "w"))
    return i, j, msg, it, len(bb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("body"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--eps", type=float, default=1e-7)
    ap.add_argument("--max-seconds", type=int, default=300)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from slp import evaluate
    b = np.array(json.load(open(a.body)), float); ev = evaluate(b)
    pairs = face_pairs(ev["comb"]["trip"])
    jobs = [(a.body, i, j, a.eps, a.max_seconds, a.out) for i, j in pairs] + [(a.body, j, i, a.eps, a.max_seconds, a.out) for i, j in pairs]
    print(time.strftime("%H:%M:%S"), "pairs", len(pairs), "jobs", len(jobs), flush=True)
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        for i, j, msg, it, F in pool.imap_unordered(job, jobs):
            print(time.strftime("%H:%M:%S"), "merge %3d <- %3d: %-28s steps %4d F %d" % (i, j, msg, it, F), "  <<<" if msg == "MERGED" else "", flush=True)


if __name__ == "__main__":
    main()
