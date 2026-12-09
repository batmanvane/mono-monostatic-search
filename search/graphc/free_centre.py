"""Same fixed-tree problem as treecase.solve_case, but the reference point is FREE (any interior point g instead
of the homogeneous centroid).  If a case stays infeasible even then, its infeasibility does not depend on the
centroid at all, and a certificate would not need the degree-4 centroid equations.
usage: free_centre.py TYPE KIND OUT.json [--limit L] [--starts S] [--workers N] [--cap C]"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def init(name, seed):
    global TP, POOL, RNG, FN, JAC, jnp
    import treecase, jax
    import jax.numpy as jnp_
    jnp = jnp_
    F = treecase.F
    TP = treecase.Type(name)
    RNG = np.random.default_rng(seed + os.getpid())
    POOL = TP.base_pool(120, RNG)

    def fn(x, trip, tri, fq, vp, vj, vk):
        b = x[:18].reshape(F, 3); g = x[18:21]
        A = b[trip]
        V = jnp.linalg.solve(A, jnp.ones((A.shape[0], 3, 1)))[..., 0]
        den = 1.0 - b @ g
        a = b / den[:, None]
        Vc = V - g
        nn = (a * a).sum(axis=1); ww = (Vc * Vc).sum(axis=1)
        s = (a[fq] * a).sum(axis=1) / nn - 1.0
        t = (Vc[vp] * Vc).sum(axis=1) / ww - 1.0
        valid = 1.0 - (b[vj] * V[vk]).sum(axis=1)
        return jnp.concatenate([s, t, valid, den, jnp.array([jnp.max(ww) * jnp.max(nn), (b * b).sum()])])

    FN = jax.jit(fn); JAC = jax.jit(jax.jacfwd(fn))


def centroid(b):
    from scipy.spatial import ConvexHull
    hull = ConvexHull(b); eq = hull.equations
    V = -eq[:, :3] / eq[:, 3:4]
    h2 = ConvexHull(V); tri = V[h2.simplices]
    d = np.abs(np.linalg.det(tri))
    return (d[:, None] * tri.sum(axis=1)).sum(axis=0) / (4 * d.sum())


def work(args):
    from scipy.optimize import minimize
    import treecase
    ci, fpar, vpar, nstarts, cap = args
    F = treecase.F; nV = TP.V
    fq = np.array([q if (fpar is not None and q >= 0) else i for i, q in enumerate(fpar or [-1] * F)])
    vp = np.array([p if (vpar is not None and p >= 0) else k for k, p in enumerate(vpar or [-1] * nV)])
    rows = np.array([i for i in range(F) if fpar is not None and fpar[i] >= 0] + [F + k for k in range(nV) if vpar is not None and vpar[k] >= 0])
    nval = len(TP.vj); a0 = F + nV
    argsj = (TP.triparr, TP.tri, fq, vp, TP.vj, TP.vk)
    best = None
    for b0 in treecase.random_starts(TP, POOL, nstarts, cap, RNG):
        g0 = centroid(b0)
        x0 = np.concatenate([b0.ravel(), g0])
        f0 = np.asarray(FN(jnp.asarray(x0), *argsj)); scale = f0[-1]
        z0 = np.concatenate([x0, [f0[rows].min()]])
        cache = {}

        def ev(z):
            key = z[:21].tobytes()
            if cache.get("k") != key:
                cache["k"] = key
                cache["f"] = np.asarray(FN(jnp.asarray(z[:21]), *argsj)); cache["J"] = np.asarray(JAC(jnp.asarray(z[:21]), *argsj))
            return cache["f"], cache["J"]

        def cons(z):
            f, _ = ev(z)
            return np.concatenate([f[rows] - z[21], f[a0:a0 + nval] - 1e-9, f[a0 + nval:a0 + nval + F] - 1e-6, [1.0 - f[-2] / cap ** 2]])

        def cons_jac(z):
            _, J = ev(z)
            z1 = lambda n: np.zeros((n, 1))
            return np.vstack([np.hstack([J[rows], -np.ones((len(rows), 1))]), np.hstack([J[a0:a0 + nval], z1(nval)]),
                              np.hstack([J[a0 + nval:a0 + nval + F], z1(F)]), np.hstack([-J[-2:-1] / cap ** 2, z1(1)])])

        try:
            r = minimize(lambda z: -z[21], z0, jac=lambda z: np.concatenate([np.zeros(21), [-1.0]]), method="SLSQP",
                         constraints=[dict(type="ineq", fun=cons, jac=cons_jac),
                                      dict(type="eq", fun=lambda z: np.array([ev(z)[0][-1] / scale - 1.0]),
                                           jac=lambda z: np.hstack([ev(z)[1][-1:] / scale, np.zeros((1, 1))]))],
                         options=dict(maxiter=250, ftol=1e-13))
            z = r.x
        except Exception:
            z = z0
        f = np.asarray(FN(jnp.asarray(z[:21]), *argsj))
        if not (np.all(np.isfinite(f)) and f[a0:a0 + nval].min() > 0 and f[a0 + nval:a0 + nval + F].min() > 0 and f[-2] <= cap ** 2 * 1.001):
            z = z0; f = f0
        val = float(f[rows].min())
        if best is None or val > best["value"]:
            best = dict(value=val, start_value=float(f0[rows].min()), slender=float(np.sqrt(f[-2])), body=z[:18].reshape(F, 3).tolist(), g=z[18:21].tolist())
    return ci, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("type"); ap.add_argument("kind"); ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--cap", type=float, default=300.0)
    a = ap.parse_args()
    import treecase
    tp = treecase.Type(a.type); cases = tp.cases(a.kind)
    idx = list(range(len(cases)))
    if a.limit:
        idx = [int(i) for i in np.random.default_rng(5).permutation(len(cases))[: a.limit]]
    import multiprocessing as mp
    mp.set_start_method("spawn")
    res = {}
    with mp.Pool(a.workers, initializer=init, initargs=(a.type, 4321)) as pool:
        for ci, r in pool.imap_unordered(work, [(ci, cases[ci][0], cases[ci][1], a.starts, a.cap) for ci in idx], chunksize=1):
            if r is not None:
                r["fpar"], r["vpar"] = cases[ci]; res[ci] = r
    json.dump(dict(type=a.type, kind=a.kind, starts=a.starts, cap=a.cap, ncases=len(cases), results=res), open(a.out, "w"))
    v = np.array([x["value"] for x in res.values()])
    print(time.strftime("%H:%M:%S"), a.type, a.kind, "FREE reference point | cases", len(v), "of", len(cases), "| feasible (value > 0):", int((v > 0).sum()),
          "| best %.4f median %.4f worst %.4f" % (v.max(), np.median(v), v.min()), flush=True)


if __name__ == "__main__":
    main()
