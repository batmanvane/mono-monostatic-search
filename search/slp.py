"""Max-min margin optimisation of a polyhedron by sequential linear programming (SLP).

State: dual points b (F x 3), P = {x : b_i.x <= 1}.  One iteration:
  1. combinatorics from Qhull (vertex = plane triple, face triangulation), re-centre on the centroid;
  2. pick for every face (except the nearest) its best blocker, for every vertex (except the farthest)
     its best neighbour: margins c_r(b) as smooth functions for the fixed combinatorics;
  3. exact Jacobian by automatic differentiation (JAX);
  4. LP:  max m  s.t.  c + J d >= m,  |d| <= Delta;   accept if the true min margin improves.
"""
import os, sys
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def combinatorics(b):
    """Return None if invalid, else dict with vertex triples, triangles, signs, centred duals, margins."""
    F = len(b)
    try:
        hull = ConvexHull(b)
    except (QhullError, ValueError):
        return None
    if len(hull.vertices) < F:
        return dict(redundant=sorted(set(range(F)) - set(hull.vertices.tolist())))
    eq = hull.equations
    if (eq[:, 3] >= -1e-13).any():
        return None
    trip = hull.simplices.copy()
    V = -eq[:, :3] / eq[:, 3:4]
    try:
        h2 = ConvexHull(V)
    except (QhullError, ValueError):
        return None
    simp = h2.simplices.copy()
    sgn = np.sign(np.linalg.det(V[simp]))
    return dict(trip=trip, simp=simp, sgn=sgn, V=V)


def _geom(b, trip, simp, sgn):
    A = b[trip]                                    # V x 3 x 3
    V = jnp.linalg.solve(A, jnp.ones((A.shape[0], 3, 1)))[..., 0]
    T = V[simp]
    d = sgn * jnp.linalg.det(T)
    vol = d.sum()
    G = (d[:, None] * T.sum(axis=1)).sum(axis=0) / (4.0 * vol)
    den = 1.0 - b @ G
    a = b / den[:, None]
    Vc = V - G
    return a, Vc


def _margins(bflat, trip, simp, sgn, fi, fp, vk, vq):
    b = bflat.reshape(-1, 3)
    a, Vc = _geom(b, trip, simp, sgn)
    s = (a[fp] * a[fi]).sum(axis=1) / (a[fi] * a[fi]).sum(axis=1) - 1.0
    t = (Vc[vq] * Vc[vk]).sum(axis=1) / (Vc[vk] * Vc[vk]).sum(axis=1) - 1.0
    return jnp.concatenate([s, t])


_margins_jit = jax.jit(_margins)
_jac_jit = jax.jit(jax.jacfwd(_margins))
_geom_jit = jax.jit(_geom)


def evaluate(b, acyclic=True):
    """Margins. acyclic=True: a face may only be blocked by a face nearer to the centroid, a vertex may
    only flow to a farther vertex (no mutual blocking of near-duplicates); any positive margin of this
    kind is also a positive free margin.  S, U always count with the free (true) margins."""
    comb = combinatorics(b)
    if comb is None:
        return dict(ok=False)
    if "redundant" in comb:
        return dict(ok=False, redundant=comb["redundant"])
    a, Vc = _geom_jit(jnp.asarray(b), comb["trip"], comb["simp"], comb["sgn"])
    a = np.asarray(a); Vc = np.asarray(Vc)
    M = a @ a.T
    nn = np.diag(M).copy()
    R = M / nn[:, None]
    np.fill_diagonal(R, -np.inf)
    s_free = R.max(axis=1) - 1.0
    fp_all = R.argmax(axis=1)
    if acyclic:
        # break mutual pairs (near-duplicate trap): the nearer face of a 2-cycle must be blocked by a
        # face that is nearer still
        Rn = np.where(nn[None, :] > nn[:, None], R, -np.inf)
        Rn[np.argmax(nn), :] = 0.0
        for j in range(len(fp_all)):
            i = fp_all[j]
            if fp_all[i] == j and nn[j] > nn[i]:
                R[j] = Rn[j]
        fp_all = R.argmax(axis=1)
    s = R.max(axis=1) - 1.0
    W = Vc @ Vc.T
    ww = np.diag(W).copy()
    T = W / ww[:, None]
    # copies of one vertex (degenerate, triangulated dual facet) are not neighbours of each other
    dup = np.abs(Vc[:, None, :] - Vc[None, :, :]).max(axis=2) < 1e-10 * np.sqrt(ww.max())
    T[dup] = -np.inf
    t_free = T.max(axis=1) - 1.0
    vq_all = T.argmax(axis=1)
    if acyclic:
        Tn = np.where(ww[None, :] > ww[:, None], T, -np.inf)
        Tn[np.argmax(ww), :] = 0.0
        for l in range(len(vq_all)):
            k = vq_all[l]
            if vq_all[k] == l and ww[l] > ww[k]:
                T[l] = Tn[l]
        vq_all = T.argmax(axis=1)
    t = T.max(axis=1) - 1.0
    root = int(np.argmax(nn)); apex = int(np.argmax(ww))
    fi = np.array([i for i in range(len(b)) if i != root])
    vk = np.array([k for k in range(len(Vc)) if not dup[apex, k]])
    worst = min(s[fi].min(), t[vk].min())
    S = int((s_free < 0).sum())
    uns = np.where(t_free < 0)[0]
    seen = []
    for k in uns:
        if not any(dup[k, j] for j in seen):
            seen.append(k)
    return dict(ok=True, a=a, Vc=Vc, s=s, t=t, root=root, apex=apex, fi=fi, fp=fp_all[fi], vk=vk, vq=vq_all[vk],
                worst=float(worst), S=S, U=len(seen), comb=comb, ndup=int(dup.sum() - len(Vc)))


def slp(b, iters=200, delta=1e-3, delta_max=2e-2, delta_min=1e-10, verbose=True, target=None, log=None, acyclic=True):
    """Maximise the min margin. Returns (b, history). Stops early when worst >= target (if given)."""
    b = np.array(b, float)
    ev = evaluate(b, acyclic=acyclic)
    if not ev["ok"]:
        raise ValueError("invalid start")
    b = ev["a"].copy()                             # centred on the centroid
    ev = evaluate(b, acyclic=acyclic)
    hist = [ev["worst"]]
    for it in range(iters):
        comb = ev["comb"]
        args = (comb["trip"], comb["simp"], comb["sgn"], ev["fi"], ev["fp"], ev["vk"], ev["vq"])
        c = np.asarray(_margins_jit(jnp.asarray(b.ravel()), *args))
        J = np.asarray(_jac_jit(jnp.asarray(b.ravel()), *args))
        n = b.size
        improved = False
        while delta >= delta_min:
            A_ub = np.hstack([-J, np.ones((len(c), 1))])
            cost = np.zeros(n + 1); cost[-1] = -1.0
            bounds = [(-delta, delta)] * n + [(None, None)]
            res = linprog(cost, A_ub=A_ub, b_ub=c, bounds=bounds, method="highs")
            if res.status != 0:
                delta *= 0.5
                continue
            d = res.x[:n].reshape(-1, 3)
            ev2 = evaluate(b + d, acyclic=acyclic)
            if ev2["ok"] and ev2["worst"] > ev["worst"]:
                pred = res.x[-1] - ev["worst"]
                act = ev2["worst"] - ev["worst"]
                b = ev2["a"].copy()
                ev = evaluate(b, acyclic=acyclic)
                if act > 0.5 * pred:
                    delta = min(delta * 2.0, delta_max)
                improved = True
                break
            delta *= 0.5
        hist.append(ev["worst"])
        if verbose and (it % 10 == 0 or not improved):
            msg = "it %4d worst %+.4e S %d U %d delta %.1e" % (it, ev["worst"], ev["S"], ev["U"], delta)
            print(msg, flush=True)
            if log:
                open(log, "a").write(msg + "\n")
        if not improved:
            break
        if target is not None and ev["worst"] >= target:
            break
    return b, hist, ev


def prune(b):
    """Drop redundant planes until every plane is a face. Returns the reduced array (or None)."""
    b = np.array(b, float)
    for _ in range(len(b)):
        comb = combinatorics(b)
        if comb is None:
            return None
        if "redundant" not in comb:
            return b
        b = np.delete(b, comb["redundant"], axis=0)
    return None


def _phi(ev, m0):
    return float(np.clip(m0 - ev["s"][ev["fi"]], 0, None).sum() + np.clip(m0 - ev["t"][ev["vk"]], 0, None).sum())


def slp_l1(b, m0=1e-3, iters=2000, delta=5e-3, delta_max=5e-2, delta_min=1e-9, verbose=False):
    """Feasibility phase: minimise the total deficit  sum_r max(0, m0 - c_r)  by SLP with slack variables.
    Returns (b, history of the deficit, ev).  Deficit 0 means mono-monostatic with all margins >= m0."""
    b = prune(b)
    ev = evaluate(b)
    if not ev["ok"]:
        raise ValueError("invalid start")
    b = ev["a"].copy()
    ev = evaluate(b)
    phi = _phi(ev, m0)
    hist = [phi]
    for it in range(iters):
        if phi == 0.0:
            break
        comb = ev["comb"]
        args = (comb["trip"], comb["simp"], comb["sgn"], ev["fi"], ev["fp"], ev["vk"], ev["vq"])
        x = jnp.asarray(b.ravel())
        c = np.asarray(_margins(x, *args))
        J = np.asarray(jax.jacfwd(_margins)(x, *args))
        act = c < m0 + 0.05                     # constraints that can become violated within a step
        c, J = c[act], J[act]
        n, r = b.size, len(c)
        improved = False
        while delta >= delta_min:
            # variables: d (n), xi (r);  min sum xi  s.t.  -J d - xi <= c - m0
            A_ub = np.hstack([-J, -np.eye(r)])
            cost = np.concatenate([np.zeros(n), np.ones(r)])
            bounds = [(-delta, delta)] * n + [(0, None)] * r
            res = linprog(cost, A_ub=A_ub, b_ub=c - m0, bounds=bounds, method="highs")
            if res.status != 0:
                delta *= 0.5
                continue
            bn = prune(b + res.x[:n].reshape(-1, 3))
            ev2 = evaluate(bn) if bn is not None else dict(ok=False)
            if ev2["ok"]:
                phi2 = _phi(ev2, m0)
                if phi2 < phi:
                    pred = phi - res.fun
                    if (phi - phi2) > 0.5 * pred:
                        delta = min(delta * 2.0, delta_max)
                    b = ev2["a"].copy(); ev = evaluate(b); phi = _phi(ev, m0)
                    improved = True
                    break
            delta *= 0.5
        hist.append(phi)
        if verbose and it % 20 == 0:
            print("it %4d F %d deficit %.5f worst %+.4f S %d U %d delta %.1e" % (it, len(b), phi, ev["worst"], ev["S"], ev["U"], delta), flush=True)
        if not improved:
            break
    return b, hist, ev
