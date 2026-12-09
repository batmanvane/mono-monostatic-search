"""Fixed-tree problem with a WEAKENED centroid condition.

True condition: the reference point G is the homogeneous centroid of the body (degree-4 equations in the vertices).
Weakened condition (the kind used for the certificates in arXiv:2401.17906, where one direction of it is used):
cut the body into tetrahedra T_j without new vertices (here: the cone from one vertex v over the fan triangles of
the faces that do not contain v).  The centroid of the body is the volume-weighted mean of the centroids
c_j = (sum of the 4 vertices)/4 of the tetrahedra, with positive weights that sum to 1.  Hence
        G = sum_j lambda_j c_j,   lambda_j >= 0,   sum_j lambda_j = 1         (G in the convex hull of the c_j)
is NECESSARY for the true centroid (take lambda_j = vol(T_j)/vol).  The relaxation forgets that the weights are
the volumes.  mode 'one': the decomposition from vertex 0 only.  mode 'all': the condition for the decompositions
from every vertex at the same time (each with its own weights), which is still necessary and is stronger.

usage: weak_centroid.py TYPE KIND MODE OUT.json [--starts S] [--workers N] [--cap C] [--limit L] [--minutes M]
value > 0 would mean: the case is feasible under the weakened condition (the relaxation is then too weak)."""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def decompositions(tp, mode):
    """tets[d, j] = 4 vertex indices, mask[d, j] = 1 for real tetrahedra (padded to equal length)."""
    import treecase
    F = treecase.F
    # face of each fan triangle in tp.tri (built face by face)
    tri_face = []
    for f in range(F):
        n = sum(f in t for t in tp.trip)
        tri_face += [f] * (n - 2)
    vs = [0] if mode == "one" else list(range(tp.V))
    lists = [[(v, int(p), int(q), int(r)) for (p, q, r), f in zip(tp.tri, tri_face) if f not in tp.trip[v]] for v in vs]
    J = max(len(l) for l in lists)
    tets = np.array([l + [l[0]] * (J - len(l)) for l in lists])
    mask = np.array([[1.0] * len(l) + [0.0] * (J - len(l)) for l in lists])
    return tets, mask


def init(name, mode, seed):
    global TP, POOL, RNG, FN, JAC, jnp, TETS, MASK, NL
    import treecase, jax
    import jax.numpy as jnp_
    jnp = jnp_
    F = treecase.F
    TP = treecase.Type(name)
    RNG = np.random.default_rng(seed + os.getpid())
    POOL = TP.base_pool(120, RNG)
    TETS, MASK = decompositions(TP, mode)
    D, J = MASK.shape
    NL = D * J
    tets = jnp.asarray(TETS); mask = jnp.asarray(MASK)

    def fn(x, trip, fq, vp, vj, vk):
        b = x[:18].reshape(F, 3); g = x[18:21]; lam = x[21:21 + D * J].reshape(D, J) * mask
        A = b[trip]
        V = jnp.linalg.solve(A, jnp.ones((A.shape[0], 3, 1)))[..., 0]
        den = 1.0 - b @ g
        a = b / den[:, None]
        Vc = V - g
        nn = (a * a).sum(axis=1); ww = (Vc * Vc).sum(axis=1)
        s = (a[fq] * a).sum(axis=1) / nn - 1.0
        t = (Vc[vp] * Vc).sum(axis=1) / ww - 1.0
        valid = 1.0 - (b[vj] * V[vk]).sum(axis=1)
        c = V[tets].mean(axis=2)                               # D x J x 3 centroids of the tetrahedra
        eq_pos = ((lam[:, :, None] * c).sum(axis=1) - g[None, :]).ravel()      # D*3
        eq_sum = lam.sum(axis=1) - 1.0                                          # D
        return jnp.concatenate([s, t, valid, den, jnp.array([jnp.max(ww) * jnp.max(nn), (b * b).sum()]), eq_pos, eq_sum])

    FN = jax.jit(fn); JAC = jax.jit(jax.jacfwd(fn))


def true_centroid_and_weights(b):
    """Exact-in-float centroid and the volume fractions of the tetrahedra of every decomposition."""
    A = b[TP.triparr]
    V = np.linalg.solve(A, np.ones((len(A), 3, 1)))[..., 0]
    P = V[TETS]                                                # D x J x 4 x 3
    vol = np.abs(np.linalg.det(P[:, :, 1:, :] - P[:, :, :1, :])) * MASK
    lam = vol / vol.sum(axis=1, keepdims=True)
    G = (lam[:, :, None] * P.mean(axis=2)).sum(axis=1)         # one centroid per decomposition (must all agree)
    return G, lam


def work(args):
    from scipy.optimize import minimize
    import treecase
    ci, fpar, vpar, nstarts, cap = args
    F = treecase.F; nV = TP.V
    fq = np.array([q if (fpar is not None and q >= 0) else i for i, q in enumerate(fpar or [-1] * F)])
    vp = np.array([p if (vpar is not None and p >= 0) else k for k, p in enumerate(vpar or [-1] * nV)])
    rows = np.array([i for i in range(F) if fpar is not None and fpar[i] >= 0] + [F + k for k in range(nV) if vpar is not None and vpar[k] >= 0])
    nval = len(TP.vj); a0 = F + nV; D = MASK.shape[0]
    i_valid = slice(a0, a0 + nval); i_den = slice(a0 + nval, a0 + nval + F); i_sl = a0 + nval + F; i_sc = i_sl + 1
    i_eq = slice(i_sc + 1, i_sc + 1 + 4 * D)
    argsj = (TP.triparr, fq, vp, TP.vj, TP.vk)
    nx = 21 + NL
    best = None; spread = 0.0
    for b0 in treecase.random_starts(TP, POOL, nstarts, cap, RNG):
        G, lam = true_centroid_and_weights(b0)
        spread = max(spread, float(np.abs(G - G[0]).max()))
        x0 = np.concatenate([b0.ravel(), G[0], lam.ravel()])
        f0 = np.asarray(FN(jnp.asarray(x0), *argsj)); scale = f0[i_sc]
        z0 = np.concatenate([x0, [f0[rows].min()]])
        cache = {}

        def ev(z):
            key = z[:nx].tobytes()
            if cache.get("k") != key:
                cache["k"] = key
                cache["f"] = np.asarray(FN(jnp.asarray(z[:nx]), *argsj)); cache["J"] = np.asarray(JAC(jnp.asarray(z[:nx]), *argsj))
            return cache["f"], cache["J"]

        def cons(z):
            f, _ = ev(z)
            return np.concatenate([f[rows] - z[nx], f[i_valid] - 1e-9, f[i_den] - 1e-6, [1.0 - f[i_sl] / cap ** 2]])

        def cons_jac(z):
            _, J = ev(z)
            z1 = lambda n: np.zeros((n, 1))
            return np.vstack([np.hstack([J[rows], -np.ones((len(rows), 1))]), np.hstack([J[i_valid], z1(nval)]),
                              np.hstack([J[i_den], z1(F)]), np.hstack([-J[i_sl:i_sl + 1] / cap ** 2, z1(1)])])

        def eq(z):
            f, _ = ev(z)
            return np.concatenate([f[i_eq], [f[i_sc] / scale - 1.0]])

        def eq_jac(z):
            _, J = ev(z)
            return np.hstack([np.vstack([J[i_eq], J[i_sc:i_sc + 1] / scale]), np.zeros((4 * D + 1, 1))])

        bounds = [(None, None)] * 21 + [(0.0, 1.0)] * NL + [(None, None)]
        try:
            r = minimize(lambda z: -z[nx], z0, jac=lambda z: np.concatenate([np.zeros(nx), [-1.0]]), method="SLSQP", bounds=bounds,
                         constraints=[dict(type="ineq", fun=cons, jac=cons_jac), dict(type="eq", fun=eq, jac=eq_jac)],
                         options=dict(maxiter=400, ftol=1e-13))
            z = r.x
        except Exception:
            z = z0
        f = np.asarray(FN(jnp.asarray(z[:nx]), *argsj))
        ok = (np.all(np.isfinite(f)) and f[i_valid].min() > 0 and f[i_den].min() > 0 and f[i_sl] <= cap ** 2 * 1.001
              and np.abs(f[i_eq]).max() < 1e-7 and z[21:nx].min() > -1e-9)
        if not ok:
            z = z0; f = f0
        val = float(f[rows].min())
        if best is None or val > best["value"]:
            b = z[:18].reshape(F, 3)
            Gt, _ = true_centroid_and_weights(b)
            A = b[TP.triparr]; V = np.linalg.solve(A, np.ones((len(A), 3, 1)))[..., 0]
            diam = np.linalg.norm(V[:, None] - V[None], axis=2).max()
            best = dict(value=val, start_value=float(f0[rows].min()), slender=float(np.sqrt(f[i_sl])), body=b.tolist(), g=z[18:21].tolist(),
                        g_shift=float(np.linalg.norm(z[18:21] - Gt[0]) / diam), converged=bool(ok))
    if best is not None:
        best["start_spread"] = spread
    return ci, best


def rrd_workers():
    try:
        return len(subprocess.run(["pgrep", "-f", os.environ.get("YIELD_PATTERN") or "^$no-such-process"], capture_output=True, text=True).stdout.split())
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("type"); ap.add_argument("kind"); ap.add_argument("mode"); ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--starts", type=int, default=20)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--cap", type=float, default=300.0)
    ap.add_argument("--minutes", type=float, default=15.0); ap.add_argument("--rrd-max", type=int, default=7)
    a = ap.parse_args()
    import treecase
    tp = treecase.Type(a.type); cases = tp.cases(a.kind)
    idx = list(range(len(cases)))
    if a.limit:
        idx = [int(i) for i in np.random.default_rng(5).permutation(len(cases))[: a.limit]]
    tets, mask = decompositions(tp, a.mode)
    print(time.strftime("%H:%M:%S"), a.type, a.kind, "weakened centroid, mode", a.mode, "| decompositions", mask.shape[0], "tetrahedra", mask.sum(axis=1).astype(int).tolist(),
          "| cases", len(idx), "starts", a.starts, flush=True)
    import multiprocessing as mp
    mp.set_start_method("spawn")
    res = {}; t0 = time.time(); last = t0; stopped = None
    with mp.Pool(a.workers, initializer=init, initargs=(a.type, a.mode, 777)) as pool:
        for ci, r in pool.imap_unordered(work, [(ci, cases[ci][0], cases[ci][1], a.starts, a.cap) for ci in idx], chunksize=1):
            if r is not None:
                r["fpar"], r["vpar"] = cases[ci]; res[ci] = r
            now = time.time()
            if now - last > 45:
                last = now; n = rrd_workers()
                print(time.strftime("%H:%M:%S"), "done", len(res), "of", len(idx), "best %.5f" % max(x["value"] for x in res.values()), "rrd", n, flush=True)
                if n > a.rrd_max:
                    stopped = "a other heavy job run with %d workers is running" % n
                elif now - t0 > 60 * a.minutes:
                    stopped = "time limit of %g minutes" % a.minutes
                if stopped:
                    pool.terminate(); break
    json.dump(dict(type=a.type, kind=a.kind, mode=a.mode, starts=a.starts, cap=a.cap, ncases=len(cases), stopped=stopped, results=res), open(a.out, "w"))
    v = np.array([x["value"] for x in res.values()])
    print(time.strftime("%H:%M:%S"), "finished" if not stopped else "STOPPED: " + stopped, "| cases", len(v), "of", len(idx), "| feasible under the weakened condition (value > 0):", int((v > 0).sum()),
          "| best %.4f median %.4f worst %.4f" % (v.max(), np.median(v), v.min()),
          "| max centroid disagreement between decompositions at the starts %.1e" % max(x.get("start_spread", 0) for x in res.values()), flush=True)


if __name__ == "__main__":
    main()
