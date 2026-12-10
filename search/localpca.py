"""Local analysis of a near-feasible body: which constraints block, in how many directions, and does a search in
the reduced subspace get further?
 1. active set: every face/vertex margin below THR (root face and apex excluded), with all near-tied witnesses
 2. SVD ("PCA") of the active Jacobian: spectrum, effective rank, gauge null space (rotation, translation, scale)
 3. LP in the full space: max tau s.t. c + J d >= tau, |d|_inf <= delta, for shrinking delta; dual = Farkas weights
 4. second order: curvature of the dual-weighted sum y.c along the null space of the blocking rows
 5. CMA-ES restricted to the top-k right singular directions, with steps beyond the linear range
usage: localpca.py BODY.json [k]"""
import json, sys, os, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from scipy.optimize import linprog
from slp import evaluate, _geom
import cma

THR = 1e-3


def pairs_of(ev, b):
    """active (kind, site, witness) triples; vertices: every neighbour within 1e-4 of the best witness"""
    a, V = ev["a"], ev["Vc"]
    M = a @ a.T; nn = np.diag(M).copy(); R = M / nn[:, None]; np.fill_diagonal(R, -np.inf)
    sets = [set(int(x) for x in t) for t in ev["comb"]["trip"]]
    nV = len(V)
    adj = [[l for l in range(nV) if l != k and len(sets[k] & sets[l]) == 2] for k in range(nV)]
    W = V @ V.T; ww = np.diag(W).copy(); T = W / ww[:, None]
    out = []
    for i in range(len(a)):
        if i == ev["root"]:
            continue
        s = R[i].max() - 1
        if s < THR:
            for j in np.where(R[i] - 1 > s - 1e-4)[0]:
                out.append(("f", i, int(j)))
    for k in range(nV):
        if k == ev["apex"] or not adj[k]:
            continue
        tk = max(T[k, l] for l in adj[k]) - 1
        if tk < THR:
            for l in adj[k]:
                if T[k, l] - 1 > tk - 1e-4:
                    out.append(("v", k, int(l)))
    return out


def make_fun(ev, P):
    comb = ev["comb"]
    trip, simp, sgn = comb["trip"], comb["simp"], comb["sgn"]
    fk = np.array([p[1] for p in P if p[0] == "f"], int); fj = np.array([p[2] for p in P if p[0] == "f"], int)
    vk = np.array([p[1] for p in P if p[0] == "v"], int); vj = np.array([p[2] for p in P if p[0] == "v"], int)

    def f(bflat):
        b = bflat.reshape(-1, 3)
        a, Vc = _geom(b, trip, simp, sgn)
        s = (a[fj] * a[fk]).sum(1) / (a[fk] * a[fk]).sum(1) - 1.0
        t = (Vc[vj] * Vc[vk]).sum(1) / (Vc[vk] * Vc[vk]).sum(1) - 1.0
        return jnp.concatenate([s, t])
    return jax.jit(f)


def site_groups(P):
    g = {}
    for r, p in enumerate(P):
        g.setdefault(p[:2], []).append(r)
    return g


def lp(c, J, groups, delta):
    """max tau: for each site the chosen witness row (best current one) >= tau.  Returns tau, d, duals."""
    rows = [max(rs, key=lambda r: c[r]) for rs in groups.values()]
    cc, JJ = c[rows], J[rows]
    n = J.shape[1]
    A = np.hstack([-JJ, np.ones((len(rows), 1))])
    cost = np.zeros(n + 1); cost[-1] = -1
    res = linprog(cost, A_ub=A, b_ub=cc, bounds=[(-delta, delta)] * n + [(None, None)], method="highs",
                  options={"time_limit": 20.0})
    if res.status != 0:
        return None, None, None, rows
    return res.x[-1], res.x[:-1], -res.ineqlin.marginals, rows


def main():
    path = sys.argv[1]; k = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    b0 = np.array(json.load(open(path)) if not path.endswith("population.json") else None, float)
    ev = evaluate(b0, acyclic=False)
    b = ev["a"].copy()                       # centred
    ev = evaluate(b, acyclic=False)
    P = pairs_of(ev, b)
    f = make_fun(ev, P); Jf = jax.jit(jax.jacfwd(f))
    c = np.asarray(f(jnp.asarray(b.ravel()))); J = np.asarray(Jf(jnp.asarray(b.ravel())))
    groups = site_groups(P)
    neg = [(key, c[max(rs, key=lambda r: c[r])]) for key, rs in groups.items() if c[max(rs, key=lambda r: c[r])] < 0]
    print("F", len(b), "S", ev["S"], "U", ev["U"], "| active sites", len(groups), "(faces %d, vertices %d)" % (
        sum(1 for g in groups if g[0] == "f"), sum(1 for g in groups if g[0] == "v")), "| witness rows", len(P),
        "| dims", b.size, "| negative:", [(g, "%.1e" % v) for g, v in neg])
    # 2. SVD of the active Jacobian (one row per site, best witness)
    rows = [max(rs, key=lambda r: c[r]) for rs in groups.values()]
    Ja = J[rows]
    U_, sv, Vt = np.linalg.svd(Ja, full_matrices=False)
    print("singular values (top 12):", np.array2string(sv[:12], precision=2), "| smallest:", np.array2string(sv[-6:], precision=1))
    rel = sv / sv[0]
    print("effective rank at 1e-3 / 1e-6 / 1e-9 of max:", int((rel > 1e-3).sum()), int((rel > 1e-6).sum()), int((rel > 1e-9).sum()),
          "of", len(rows), "rows; free directions (nullity):", b.size - int((rel > 1e-9).sum()))
    energy = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    print("directions for 90/99/99.9 % of the Jacobian energy:", [int(np.searchsorted(energy, q) + 1) for q in (0.9, 0.99, 0.999)])
    # 3. LP at shrinking trust regions
    scale = np.abs(b).max()
    last = None
    for delta in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        tau, d, y, r = lp(c, J, groups, delta * scale)
        if tau is None:
            print("delta %.0e: LP failed" % delta); continue
        cnew = np.asarray(f(jnp.asarray(b.ravel() + d)))
        tr = min(cnew[max(rs, key=lambda q: cnew[q])] if True else 0 for rs in groups.values())
        w = y / y.sum() if y.sum() > 0 else y
        top = np.argsort(-w)[:8]
        print("delta %.0e: linear tau %+.2e, true min after step %+.2e | Farkas weights:" % (delta, tau, tr),
              ", ".join("%s%d:%.2f" % (P[r[q]][0], P[r[q]][1], w[q]) for q in top if w[q] > 0.01))
        last = (delta, tau, d, y, r)
    # 4. second order along the null space of the weighted blocking rows
    if last is not None:
        delta, tau, d, y, r = last
        sel = [q for q in range(len(r)) if y[q] > 1e-6 * y.max()]
        Jb = J[[r[q] for q in sel]]
        _, svb, Vtb = np.linalg.svd(Jb)
        N = Vtb[int((svb > 1e-9 * svb[0]).sum()):].T          # null space of blocking rows
        yv = np.zeros(len(P)); yv[[r[q] for q in sel]] = y[sel]
        g = lambda x: jnp.dot(jnp.asarray(yv), f(x))
        H = np.asarray(jax.hessian(g)(jnp.asarray(b.ravel())))
        Hn = N.T @ H @ N
        ev_ = np.linalg.eigvalsh(Hn) if Hn.size else np.array([])
        print("blocking rows", len(sel), "| null space dim", N.shape[1], "| curvature of y.c there: max %+.2e min %+.2e, positive %d" % (
            ev_.max() if ev_.size else 0, ev_.min() if ev_.size else 0, int((ev_ > 1e-9 * max(1, abs(ev_).max())).sum()) if ev_.size else 0))
    # 5. CMA-ES in the top-k right singular directions, on the true (re-evaluated) problem
    B = Vt[:k].T
    def obj(z):
        bb = b.ravel() + B @ (np.asarray(z) * scale)
        e = evaluate(bb.reshape(-1, 3), acyclic=False)
        if not e["ok"]:
            return 1.0
        a_, V_ = e["a"], e["Vc"]
        M = a_ @ a_.T; nn = np.diag(M).copy(); R = M / nn[:, None]; np.fill_diagonal(R, -np.inf); s = R.max(1) - 1
        s = np.delete(s, e["root"])
        sets = [set(int(x) for x in t) for t in e["comb"]["trip"]]
        W = V_ @ V_.T; ww = np.diag(W).copy(); T = W / ww[:, None]
        nV = len(V_); tt = []
        for kk in range(nV):
            if kk == e["apex"]:
                continue
            nb = [l for l in range(nV) if l != kk and len(sets[kk] & sets[l]) == 2]
            if nb:
                tt.append(max(T[kk, l] for l in nb) - 1)
        m = np.concatenate([s, tt])
        return float(np.maximum(0, 1e-6 - m).sum())
    v0 = obj(np.zeros(k))
    best = v0
    sigs = [float(x) for x in os.environ.get("SIGMAS", "1e-6,1e-5,1e-4,1e-3").split(",")]
    for sig in sigs:
        es = cma.CMAEvolutionStrategy(np.zeros(k), sig, {"verbose": -9, "maxfevals": int(os.environ.get("EVALS", 3000)), "seed": 1})
        es.optimize(obj)
        bb = (b.ravel() + B @ (np.asarray(es.result.xbest) * scale)).reshape(-1, 3)
        e = evaluate(bb, acyclic=False)
        print("CMA in top-%d subspace, sigma %.0e: hinge violation %.2e -> %.2e | S %d U %d" % (k, sig, v0, es.result.fbest, e["S"], e["U"]), flush=True)
        if e["S"] == 1 and e["U"] == 1:
            json.dump(bb.tolist(), open(path.replace(".json", "_pca_k%d.json" % k), "w")); print("VALID candidate saved")


if __name__ == "__main__":
    main()
