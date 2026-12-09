"""Weakened-centroid test, evaluated by linear programming.

For a FIXED body the admissible reference points under the weakened condition form a polytope
    Q = intersection over the decompositions d of  conv{ centroids of the tetrahedra of d },
and "face i tips towards its parent q with margin m", i.e.  a_q.a_i/|a_i|^2 - 1 >= m  with a = b/(1 - b.G), is
LINEAR in G:   (b_q.b_i)(1 - b_i.G) >= (1 + m)|b_i|^2 (1 - b_q.G)     (both denominators are positive inside the body).
So  phi(body) = max over G in Q of the smallest margin  is found exactly by bisection on m with small LPs
(variables: G and the weights of all decompositions).  phi > 0 for some body of a case means: the case is feasible
under the weakened condition.  The search over bodies is heuristic (SLSQP from many starts, then Nelder-Mead on phi).

usage: weak_lp.py TYPE MODE OUT.json [--starts S] [--workers N] [--cap C] [--limit L] [--minutes M] [--nm EVALS] [--cases i,j,..]
MODE one|all as in weak_centroid.py.  Faces only."""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weak_centroid as wc


def geometry(b):
    """vertices, validity slack, true centroid, slenderness (R_max/h_min about the true centroid)."""
    tp = wc.TP
    try:
        A = b[tp.triparr]
        V = np.linalg.solve(A, np.ones((len(A), 3, 1)))[..., 0]
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(V)):
        return None
    valid = (1.0 - (b[tp.vj] * V[tp.vk]).sum(axis=1)).min()
    T = V[tp.tri]; d = np.abs(np.linalg.det(T))
    if valid <= 1e-9 or d.sum() <= 0:
        return None
    G = (d[:, None] * T.sum(axis=1)).sum(axis=0) / (4.0 * d.sum())
    den = 1.0 - b @ G
    if den.min() <= 0:
        return None
    a = b / den[:, None]
    sl = np.sqrt(((V - G) ** 2).sum(axis=1).max() * (a * a).sum(axis=1).max())
    return V, valid, G, sl


def phi(b, fpar, V=None, lo=-30.0, hi=3.0, steps=17, full=False):
    """max over G in Q(b) of min_i margin_i, by bisection with LPs.  Returns (value, G)."""
    from scipy.optimize import linprog
    if V is None:
        g = geometry(b)
        if g is None:
            return -1e3, None
        V = g[0]
    D, J = wc.MASK.shape
    C = V[wc.TETS].mean(axis=2)                      # D x J x 3
    n = 3 + D * J
    Aeq = np.zeros((4 * D, n)); beq = np.zeros(4 * D)
    for d in range(D):
        for k in range(3):
            Aeq[3 * d + k, 3 + d * J:3 + (d + 1) * J] = C[d, :, k] * wc.MASK[d]
            Aeq[3 * d + k, k] = -1.0
        Aeq[3 * D + d, 3 + d * J:3 + (d + 1) * J] = wc.MASK[d]; beq[3 * D + d] = 1.0
    bounds = [(None, None)] * 3 + [(0.0, 1.0 if mk else 0.0) for mk in wc.MASK.ravel()]
    rows = [(i, q) for i, q in enumerate(fpar) if q >= 0]
    bb = (b * b).sum(axis=1)

    def feasible(m):
        Aub = np.zeros((len(rows), n)); bub = np.zeros(len(rows))
        for r, (i, q) in enumerate(rows):
            w = b[q] @ b[i]
            Aub[r, :3] = w * b[i] - (1.0 + m) * bb[i] * b[q]
            bub[r] = w - (1.0 + m) * bb[i]
        res = linprog(np.zeros(n), A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
        return (res.status == 0), ((res.x.copy() if full else res.x[:3]) if res.status == 0 else None)

    ok, G = feasible(lo)
    if not ok:
        return lo, None
    okh, Gh = feasible(hi)
    if okh:
        return hi, Gh
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        ok, g = feasible(mid)
        if ok:
            lo, G = mid, g
        else:
            hi = mid
    return lo, G


def slsqp_body(b0, fpar, cap, warm=None, maxiter=250):
    """One SLSQP run of weak_centroid's smooth formulation; returns the final body (converged or not) or None."""
    from scipy.optimize import minimize
    import treecase
    jnp = wc.jnp
    tp = wc.TP; F = treecase.F; nV = tp.V
    fq = np.array([q if q >= 0 else i for i, q in enumerate(fpar)]); vp = np.arange(nV)
    rows = np.array([i for i in range(F) if fpar[i] >= 0])
    nval = len(tp.vj); a0 = F + nV; D = wc.MASK.shape[0]
    i_valid = slice(a0, a0 + nval); i_den = slice(a0 + nval, a0 + nval + F); i_sl = a0 + nval + F; i_sc = i_sl + 1
    i_eq = slice(i_sc + 1, i_sc + 1 + 4 * D)
    argsj = (tp.triparr, fq, vp, tp.vj, tp.vk); nx = 21 + wc.NL
    if warm is None:
        G, lam = wc.true_centroid_and_weights(b0)
        x0 = np.concatenate([b0.ravel(), G[0], lam.ravel()])
    else:
        x0 = np.concatenate([b0.ravel(), warm])               # warm = LP solution (G, weights): exactly admissible
    f0 = np.asarray(wc.FN(jnp.asarray(x0), *argsj)); scale = f0[i_sc]
    z0 = np.concatenate([x0, [f0[rows].min()]])
    cache = {}

    def ev(z):
        key = z[:nx].tobytes()
        if cache.get("k") != key:
            cache["k"] = key
            cache["f"] = np.asarray(wc.FN(jnp.asarray(z[:nx]), *argsj)); cache["J"] = np.asarray(wc.JAC(jnp.asarray(z[:nx]), *argsj))
        return cache["f"], cache["J"]

    z1 = lambda k: np.zeros((k, 1))
    cons = lambda z: (lambda f: np.concatenate([f[rows] - z[nx], f[i_valid] - 1e-9, f[i_den] - 1e-6, [1.0 - f[i_sl] / cap ** 2]]))(ev(z)[0])
    cj = lambda z: (lambda J: np.vstack([np.hstack([J[rows], -np.ones((len(rows), 1))]), np.hstack([J[i_valid], z1(nval)]),
                                         np.hstack([J[i_den], z1(F)]), np.hstack([-J[i_sl:i_sl + 1] / cap ** 2, z1(1)])]))(ev(z)[1])
    eq = lambda z: (lambda f: np.concatenate([f[i_eq], [f[i_sc] / scale - 1.0]]))(ev(z)[0])
    ej = lambda z: (lambda J: np.hstack([np.vstack([J[i_eq], J[i_sc:i_sc + 1] / scale]), z1(4 * D + 1)]))(ev(z)[1])
    try:
        r = minimize(lambda z: -z[nx], z0, jac=lambda z: np.concatenate([np.zeros(nx), [-1.0]]), method="SLSQP",
                     bounds=[(None, None)] * 21 + [(0.0, 1.0)] * wc.NL + [(None, None)],
                     constraints=[dict(type="ineq", fun=cons, jac=cj), dict(type="eq", fun=eq, jac=ej)], options=dict(maxiter=maxiter, ftol=1e-12))
        return r.x[:18].reshape(F, 3)
    except Exception:
        return None


def alternate(b, fpar, cap, rounds=6):
    """SLSQP from the LP-optimal point of the current body, LP again, and so on: local optimum of the relaxed problem."""
    g = geometry(b)
    if g is None or g[3] > cap * 1.01:
        return None
    v, x = phi(b, fpar, g[0], full=True)
    if x is None:
        return None
    best = (v, b.copy())
    for _ in range(rounds):
        b1 = slsqp_body(best[1], fpar, cap, warm=x, maxiter=200)
        if b1 is None or not np.all(np.isfinite(b1)):
            break
        g1 = geometry(b1)
        if g1 is None or g1[3] > cap * 1.01:
            break
        v1, x1 = phi(b1, fpar, g1[0], full=True)
        if x1 is None or v1 <= best[0] + 1e-5:
            break
        best = (v1, b1.copy()); x = x1
    return best


def work(args):
    from scipy.optimize import minimize
    import treecase
    ci, fpar, nstarts, cap, nm, seeds = args
    F = treecase.F
    best = None; start_vals = []

    def score(b):
        g = geometry(b)
        if g is None:
            return -1e3, None, None
        V, valid, Gt, sl = g
        if sl > cap * 1.01:
            return -1e3, None, None
        v, G = phi(b, fpar, V)
        return v, G, sl

    seed_val = None
    for sb in seeds:                                  # bodies found earlier (true centroid or weakened), as candidates
        sb = np.array(sb, float)
        v, G, sl = score(sb)
        seed_val = v if seed_val is None else max(seed_val, v)
        if G is not None and (best is None or v > best[0]):
            best = (v, sb.copy(), G, sl)
    for b0 in (treecase.random_starts(wc.TP, wc.POOL, nstarts, cap, wc.RNG) if nstarts > 0 else []):
        v0, _, _ = score(b0); start_vals.append(v0)
        cands = [b0]
        b1 = slsqp_body(b0, fpar, cap)
        if b1 is not None and np.all(np.isfinite(b1)):
            cands.append(b1)
        if b1 is not None and np.all(np.isfinite(b1)):
            r = alternate(b1, fpar, cap, rounds=4)
            if r is not None:
                cands.append(r[1])
        for b in cands:
            v, G, sl = score(b)
            if best is None or v > best[0]:
                best = (v, b.copy(), G, sl)
    if best is None or best[2] is None:
        return ci, None
    alt_gain = 0.0
    r = alternate(best[1], fpar, cap)
    if r is not None and r[0] > best[0]:
        v, G, sl = score(r[1])
        if G is not None and v > best[0]:
            alt_gain = v - best[0]
            best = (v, r[1], G, sl)
    nm_gain = 0.0
    if nm > 0:
        f = lambda x: -score(x.reshape(F, 3))[0]
        r = minimize(f, best[1].ravel(), method="Nelder-Mead", options=dict(maxfev=nm, xatol=1e-9, fatol=1e-9, adaptive=True,
                                                                         initial_simplex=None))
        v, G, sl = score(r.x.reshape(F, 3))
        if v > best[0] and G is not None:
            nm_gain = v - best[0]
            best = (v, r.x.reshape(F, 3).copy(), G, sl)
    v, b, G, sl = best
    g = geometry(b)
    diam = np.linalg.norm(g[0][:, None] - g[0][None], axis=2).max()
    return ci, dict(value=float(v), body=b.tolist(), g=[float(x) for x in G], slender=float(sl), g_shift=float(np.linalg.norm(G - g[2]) / diam),
                    best_start=float(max(start_vals)) if start_vals else None, seed_value=seed_val, alt_gain=float(alt_gain), nm_gain=float(nm_gain), fpar=fpar, vpar=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("type"); ap.add_argument("mode"); ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--starts", type=int, default=20)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--cap", type=float, default=300.0)
    ap.add_argument("--minutes", type=float, default=15.0); ap.add_argument("--rrd-max", type=int, default=7)
    ap.add_argument("--nm", type=int, default=400); ap.add_argument("--cases", default="")
    ap.add_argument("--seed", default="", help="comma separated result files whose best bodies are used as candidates")
    a = ap.parse_args()
    import treecase
    tp = treecase.Type(a.type); cases = tp.cases("faces")
    idx = list(range(len(cases)))
    if a.cases:
        idx = [int(x) for x in a.cases.split(",")]
    elif a.limit:
        idx = [int(i) for i in np.random.default_rng(5).permutation(len(cases))[: a.limit]]
    print(time.strftime("%H:%M:%S"), a.type, "faces only, weakened centroid by LP, mode", a.mode, "| cases", len(idx), "starts", a.starts, "nm", a.nm, flush=True)
    import multiprocessing as mp
    mp.set_start_method("spawn")
    res = {}; t0 = time.time(); last = t0; stopped = None
    with mp.Pool(a.workers, initializer=wc.init, initargs=(a.type, a.mode, 4242)) as pool:
        seeds = {ci: [] for ci in idx}
        for fn in [x for x in a.seed.split(",") if x]:
            sd = json.load(open(fn))["results"]
            for ci in idx:
                if str(ci) in sd:
                    assert sd[str(ci)]["fpar"] == cases[ci][0], "case numbering differs"
                    seeds[ci].append(sd[str(ci)]["body"])
        for ci, r in pool.imap_unordered(work, [(ci, cases[ci][0], a.starts, a.cap, a.nm, seeds[ci]) for ci in idx], chunksize=1):
            if r is not None:
                res[ci] = r
            now = time.time()
            if now - last > 45:
                last = now; n = wc.rrd_workers()
                print(time.strftime("%H:%M:%S"), "done", len(res), "of", len(idx), "best %.5f" % max(x["value"] for x in res.values()), "rrd", n, flush=True)
                json.dump(dict(type=a.type, kind="faces", mode=a.mode, starts=a.starts, cap=a.cap, ncases=len(cases), results=res), open(a.out, "w"))
                if n > a.rrd_max:
                    stopped = "a other heavy job run with %d workers is running" % n
                elif now - t0 > 60 * a.minutes:
                    stopped = "time limit of %g minutes" % a.minutes
                if stopped:
                    pool.terminate(); break
    json.dump(dict(type=a.type, kind="faces", mode=a.mode, starts=a.starts, cap=a.cap, nm=a.nm, ncases=len(cases), stopped=stopped, results=res), open(a.out, "w"))
    v = np.array([x["value"] for x in res.values()])
    print(time.strftime("%H:%M:%S"), "finished" if not stopped else "STOPPED: " + stopped, "| cases", len(v), "of", len(idx),
          "| feasible under the weakened condition (value > 0):", int((v > 0).sum()), "| best %.4f median %.4f worst %.4f" % (v.max(), np.median(v), v.min()), flush=True)


if __name__ == "__main__":
    main()
