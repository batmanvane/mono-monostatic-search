"""Weg 3, structure first: solve for the planes with PRESCRIBED witnesses (a fixed tipping tree for the faces and a fixed
ascent tree for the vertices), so that a flat hill cannot survive: every vertex except the apex must become lower than
its prescribed parent. Sequential LP (HiGHS) on the L1 deficit of the prescribed margins, combinatorics recomputed
every step, witnesses carried over by plane-triple identity.
For nearly feasible bodies with a hill (two extra unstable vertices A, B joined by a tiny edge) the variants are:
  A -> B and B -> one of its other neighbours,  or  B -> A and A -> one of its other neighbours,
optionally with a second level (that neighbour -> one of its other neighbours).
usage: treefix.py OUTDIR BODY.json [BODY.json ...] [--workers 20] [--iters 400]"""
import argparse
import itertools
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


def neighbours(trip):
    pairs = {}
    for k, t in enumerate(trip):
        s = sorted(int(x) for x in t)
        for e in ((s[0], s[1]), (s[0], s[2]), (s[1], s[2])):
            pairs.setdefault(e, []).append(k)
    nb = [set() for _ in range(len(trip))]
    for ks in pairs.values():
        for x in ks:
            nb[x].update(y for y in ks if y != x)
    return nb


def keyof(trip, k):
    return tuple(sorted(int(x) for x in trip[k]))


def solve(b, vparent_keys, iters=400, m0=1e-7, delta=1e-5, delta_max=3e-3):
    """L1-SLP with prescribed vertex parents (by plane-triple keys); face witnesses and all other vertex witnesses
    are the current best ones. Returns (b, ev, deficit)."""
    from scipy.optimize import linprog
    import jax.numpy as jnp
    from slp import evaluate, prune, _margins, _jac_jit, _margins_jit

    def setup(b):
        ev = evaluate(b)
        if not ev["ok"]:
            return None
        trip = ev["comb"]["trip"]
        kidx = {keyof(trip, k): k for k in range(len(trip))}
        vk, vq = list(ev["vk"]), list(ev["vq"])
        for ck, pk in vparent_keys.items():
            if ck in kidx and pk in kidx:
                k, p = kidx[ck], kidx[pk]
                if k in vk:
                    vq[vk.index(k)] = p
        args = (ev["comb"]["trip"], ev["comb"]["simp"], ev["comb"]["sgn"], ev["fi"], ev["fp"], np.array(vk), np.array(vq))
        return ev, args

    b = prune(np.array(b, float))
    st = setup(b)
    if st is None:
        return b, None, np.inf
    ev, args = st
    b = ev["a"].copy()
    st = setup(b); ev, args = st
    c = np.asarray(_margins_jit(jnp.asarray(b.ravel()), *args))
    phi = float(np.maximum(m0 - c, 0).sum())
    for it in range(iters):
        if phi == 0.0:
            break
        J = np.asarray(_jac_jit(jnp.asarray(b.ravel()), *args))
        act = c < m0 + 0.05
        cc, JJ = c[act], J[act]
        n, r = b.size, len(cc)
        improved = False
        while delta >= 1e-11:
            A_ub = np.hstack([-JJ, -np.eye(r)])
            cost = np.concatenate([np.zeros(n), np.ones(r)])
            bounds = [(-delta, delta)] * n + [(0, None)] * r
            res = linprog(cost, A_ub=A_ub, b_ub=cc - m0, bounds=bounds, method="highs")
            if res.status != 0:
                delta *= 0.5
                continue
            bn = prune(b + res.x[:n].reshape(-1, 3))
            if bn is None or len(bn) != len(b):
                delta *= 0.5
                continue
            st2 = setup(bn)
            if st2 is None:
                delta *= 0.5
                continue
            ev2, args2 = st2
            c2 = np.asarray(_margins_jit(jnp.asarray(bn.ravel()), *args2))
            phi2 = float(np.maximum(m0 - c2, 0).sum())
            if phi2 < phi:
                if phi - phi2 > 0.5 * (phi - res.fun):
                    delta = min(2 * delta, delta_max)
                b, ev, args, c, phi = bn, ev2, args2, c2, phi2
                improved = True
                break
            delta *= 0.5
        if not improved:
            break
    return b, evaluate(b), phi


def widest_paths(nb, rho, src, dst, k=3):
    """up to k paths from src to dst that maximise the lowest rho on the way (bottleneck paths), found by a widest-path
    search and then by forbidding the first edge of the previous path"""
    import heapq
    paths, banned = [], set()
    for _ in range(k):
        best = {src: rho[src]}; prev = {src: None}
        heap = [(-rho[src], src)]
        while heap:
            w, x = heapq.heappop(heap); w = -w
            if x == dst:
                break
            if w < best.get(x, -1):
                continue
            for y in nb[x]:
                if (x, y) in banned:
                    continue
                wy = min(w, rho[y])
                if wy > best.get(y, -1):
                    best[y] = wy; prev[y] = x; heapq.heappush(heap, (-wy, y))
        if dst not in prev:
            break
        path = [dst]
        while prev[path[-1]] is not None:
            path.append(prev[path[-1]])
        path = path[::-1]
        paths.append(path)
        banned.add((path[0], path[1]))
    return paths


def variants_paths(ev):
    """prescribe the whole ascent from each hill vertex to the apex along a bottleneck path (over the pass)"""
    trip = ev["comb"]["trip"]
    t = ev["t"]
    hill = [int(k) for k in range(len(t)) if t[k] < 0 and k != ev["apex"]]
    if not hill:
        return []
    nb = neighbours(trip)
    rho = np.linalg.norm(ev["Vc"], axis=1)
    out = []
    for X in hill:
        for path in widest_paths(nb, rho, X, ev["apex"], k=3):
            v = {keyof(trip, path[i]): keyof(trip, path[i + 1]) for i in range(len(path) - 1)}
            others = [h for h in hill if h != X and h not in path]
            for h in others:                       # the other hill vertices point to X or into the path
                cands = [y for y in nb[h] if y in path] or [X]
                v[keyof(trip, h)] = keyof(trip, cands[0])
            out.append(v)
    return out


def variants(ev, depth2=True):
    vp = variants_paths(ev)
    return vp + variants_local(ev, depth2)


def variants_local(ev, depth2=True):
    """prescribed parents for the hill vertices (by plane-triple keys)"""
    trip = ev["comb"]["trip"]
    t = ev["t"]
    hill = [int(k) for k in range(len(t)) if t[k] < 0 and k != ev["apex"]]
    if len(hill) != 2:
        return []
    A, B = hill
    nb = neighbours(trip)
    out = []
    for X, Y in ((A, B), (B, A)):           # X -> Y, then Y -> Z (Z another neighbour of Y)
        for Z in sorted(nb[Y] - {X}):
            base = {keyof(trip, X): keyof(trip, Y), keyof(trip, Y): keyof(trip, Z)}
            out.append(base)
            if depth2:
                for W in sorted(nb[Z] - {Y}):
                    v = dict(base); v[keyof(trip, Z)] = keyof(trip, W); out.append(v)
        for Z in sorted(nb[X] - {Y}):        # X jumps directly elsewhere, Y -> X
            base = {keyof(trip, X): keyof(trip, Z), keyof(trip, Y): keyof(trip, X)}
            out.append(base)
    return out


def job(args):
    path, vi, iters, outdir = args
    from slp import evaluate, slp
    d = json.load(open(path))
    b = np.array(d["b"] if isinstance(d, dict) else d, float)
    ev = evaluate(b)
    vs = variants(ev)
    if vi >= len(vs):
        return path, vi, None, "no variant"
    bb, ev2, phi = solve(b, vs[vi], iters=iters)
    if ev2 is None or not ev2["ok"]:
        return path, vi, None, "invalid"
    res = (len(bb), int(ev2["S"]), int(ev2["U"]), float(ev2["worst"]), phi)
    if ev2["S"] == 1 and ev2["U"] == 1 and ev2["worst"] > 0:
        bp, _, evp = slp(bb, iters=300, verbose=False)
        name = "F%d_%s_v%d.json" % (len(bp), os.path.basename(os.path.dirname(path)) + "_" + os.path.basename(path)[:-5], vi)
        json.dump(bp.tolist(), open(os.path.join(outdir, name), "w"))
        return path, vi, res + (float(evp["worst"]),), "SUCCESS"
    return path, vi, res, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("bodies", nargs="+")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--iters", type=int, default=400)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from slp import evaluate
    jobs = []
    for p in a.bodies:
        d = json.load(open(p))
        ev = evaluate(np.array(d["b"] if isinstance(d, dict) else d, float))
        nv = len(variants(ev))
        jobs += [(p, v, a.iters, a.out) for v in range(nv)]
    print(time.strftime("%H:%M:%S"), "jobs", len(jobs), flush=True)
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        for path, vi, res, msg in pool.imap_unordered(job, jobs):
            print(time.strftime("%H:%M:%S"), path.split("runs/")[-1][-70:], "variant %2d" % vi, "->", res, msg, flush=True)





def chase(b, rounds=10, iters=300, which=0, say=None):
    """repeat: find the extra unstable vertices, prescribe their ascent to the apex over the pass (keeping all earlier
    prescriptions), re-solve. which = index of the path variant used for each new hill (0 = widest path)."""
    from slp import evaluate
    presc = {}
    b = np.array(b, float)
    for r in range(rounds):
        ev = evaluate(b)
        if not ev["ok"]:
            return b, ev, presc, "invalid"
        V = ev["Vc"]
        W = V @ V.T; ww = np.diag(W).copy(); T = W / ww[:, None]; np.fill_diagonal(T, -np.inf)
        tf = T.max(axis=1) - 1
        uns = [k for k in range(len(V)) if tf[k] < 0]
        if say:
            say("round %d: F %d S %d U %d unstable %d prescribed %d" % (r, len(b), ev["S"], ev["U"], len(uns), len(presc)))
        if ev["S"] == 1 and ev["U"] == 1 and ev["worst"] > 0:
            return b, ev, presc, "SUCCESS"
        if ev["S"] > 1:
            pass
        apex = int(np.argmax(ww))
        trip = ev["comb"]["trip"]
        nb = neighbours(trip)
        rho = np.sqrt(ww)
        for X in uns:
            if X == apex:
                continue
            paths = widest_paths(nb, rho, X, apex, k=which + 1)
            if not paths:
                continue
            path = paths[min(which, len(paths) - 1)]
            for i in range(len(path) - 1):
                presc[keyof(trip, path[i])] = keyof(trip, path[i + 1])
        b, ev2, phi = solve(b, presc, iters=iters)
        if ev2 is None:
            return b, ev2, presc, "invalid"
    ev = evaluate(b)
    return b, ev, presc, "rounds exhausted"


def job_chase(args):
    path, which, rounds, outdir = args
    from slp import evaluate, slp
    d = json.load(open(path))
    b = np.array(d["b"] if isinstance(d, dict) else d, float)
    bb, ev, presc, msg = chase(b, rounds=rounds, which=which)
    if ev is None or not ev["ok"]:
        return path, which, None, msg
    res = (len(bb), int(ev["S"]), int(ev["U"]), float(ev["worst"]), len(presc))
    if msg == "SUCCESS":
        bp, _, evp = slp(bb, iters=300, verbose=False)
        name = "F%d_%s_w%d.json" % (len(bp), os.path.basename(os.path.dirname(path)) + "_" + os.path.basename(path)[:-5], which)
        json.dump(bp.tolist(), open(os.path.join(outdir, name), "w"))
        res = res + (float(evp["worst"]),)
    return path, which, res, msg


def main_chase():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("bodies", nargs="+")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(p, w, a.rounds, a.out) for p in a.bodies for w in (0, 1, 2)]
    print(time.strftime("%H:%M:%S"), "jobs", len(jobs), flush=True)
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        for path, w, res, msg in pool.imap_unordered(job_chase, jobs):
            print(time.strftime("%H:%M:%S"), path.split("runs/")[-1][-70:], "path variant %d" % w, "->", res, msg, flush=True)


if __name__ == "__main__":
    if "--chase" in sys.argv:
        sys.argv.remove("--chase")
        main_chase()
    else:
        main()
