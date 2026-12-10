"""Idea 5b: bodies as shadows of 4D polytopes with few facets.
Q = {y in R^4 : C y <= 1} with m facets (C: m x 4), P = projection of Q to R^3 (drop the 4th coordinate after a
per-axis scaling, so long bodies are reachable). A 4D polytope with m facets casts a shadow with up to O(m^2) faces,
so 4m + 4 parameters generate many structurally coupled faces: a new, much smaller shape space than "F free planes".
Evaluation is pure numpy (no JIT recompiles for changing face counts): hull of the projected vertices, coplanar
triangles merged into faces, centroid from the tetrahedra, margins as in slp.py (free witnesses).
Objective for CMA-ES: hinge violation with margin M0 (except the nearest face and the farthest vertex) + small face term.
usage: shadow4d.py OUTDIR --m 10 12 14 --runs 40 --workers 20 --hours 6"""
import json, os, sys, time, argparse, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection

M0 = 1e-4
SIMPLEX = np.array([[1, 1, 1, -1 / 5 ** 0.5], [1, -1, -1, -1 / 5 ** 0.5], [-1, 1, -1, -1 / 5 ** 0.5],
                    [-1, -1, 1, -1 / 5 ** 0.5], [0, 0, 0, 4 / 5 ** 0.5]], float)   # normals of a regular 4-simplex


def shadow(theta, m):
    C = theta[:4 * m].reshape(m, 4)
    sc = np.exp(theta[4 * m:4 * m + 4])
    hs = np.hstack([C, -np.ones((m, 1))])
    try:
        Y = HalfspaceIntersection(hs, np.zeros(4)).intersections
    except Exception:
        return None
    if not np.all(np.isfinite(Y)) or np.abs(Y).max() > 1e3:
        return None
    X = (Y * sc)[:, :3]
    try:
        H = ConvexHull(X)
    except Exception:
        return None
    return X, H


def geometry(X, H, tol=1e-9):
    """merge coplanar hull triangles; returns planes b (b.x <= 1, origin inside), vertex coords, faces, edges"""
    eq = H.equations                               # n.x + d <= 0, |n| = 1
    keys = {}
    fid = np.empty(len(eq), int)
    for t, e in enumerate(eq):
        k = None
        for kk, e2 in keys.items():
            if np.abs(e - e2).max() < tol:
                k = kk; break
        if k is None:
            k = len(keys); keys[k] = e
        fid[t] = k
    E = np.array([keys[k] for k in range(len(keys))])
    if (E[:, 3] >= -1e-12).any():
        return None
    b = E[:, :3] / (-E[:, 3:4])
    vidx = np.unique(H.simplices)
    # true edges: hull edges whose two triangles belong to different faces
    edges = set()
    for t, nbrs in enumerate(H.neighbors):
        simp = H.simplices[t]
        for j, u in enumerate(nbrs):
            if fid[u] != fid[t]:
                a, c = sorted(int(x) for x in np.delete(simp, j))
                edges.add((a, c))
    return b, vidx, edges, fid


def margins(X, H, b, vidx, edges):
    P = X[H.simplices]                              # triangles; volume and centroid via tetrahedra with the origin
    vol6 = np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2]))
    vol6 = np.abs(vol6)                             # qhull triangles are not oriented; the origin is inside, so |.|
    V = vol6.sum()
    if V <= 0:
        return None
    G = (vol6[:, None] * P.sum(1)).sum(0) / (4 * V)
    den = 1 - b @ G
    if (den <= 0).any():
        return None
    a = b / den[:, None]
    M = a @ a.T; nn = np.diag(M).copy(); R = M / nn[:, None]; np.fill_diagonal(R, -np.inf)
    s = R.max(1) - 1
    root = int(np.argmax(nn))
    Vc = X - G
    ww = (Vc * Vc).sum(1)
    adj = {k: [] for k in vidx}
    for i, j in edges:
        adj[i].append(j); adj[j].append(i)
    apex = int(vidx[np.argmax(ww[vidx])])
    t = {}
    for k in vidx:
        if adj[k]:
            t[k] = max(Vc[l] @ Vc[k] for l in adj[k]) / ww[k] - 1
    sf = np.delete(s, root)
    tv = np.array([t[k] for k in t if k != apex])
    return s, sf, tv, root, apex


def score(theta, m):
    r = shadow(theta, m)
    if r is None:
        return 1e3, None
    X, H = r
    g = geometry(X, H)
    if g is None:
        return 1e3, None
    b, vidx, edges, fid = g
    mm = margins(X, H, b, vidx, edges)
    if mm is None:
        return 1e3, None
    s, sf, tv, root, apex = mm
    v = float(np.maximum(M0 - sf, 0).sum() + np.maximum(M0 - tv, 0).sum())
    S = int((s < 0).sum()); U = int((tv < 0).sum()) + 1
    return v + 1e-6 * len(b), dict(F=len(b), S=S, U=U, v=v, b=b)


def run(job):
    m, seed, hours, out = job
    import cma
    rng = np.random.default_rng(seed)
    best = None
    t0 = time.time()
    restart = 0
    while time.time() - t0 < hours * 3600:
        n = rng.normal(size=(m, 4)); n[:5] = SIMPLEX + 0.1 * rng.normal(size=(5, 4))   # bounded start
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        C = n / rng.uniform(0.5, 1.0, (m, 1))
        th0 = np.r_[C.ravel(), np.log(np.array([rng.uniform(1.5, 4.0), 1.0, rng.uniform(0.5, 1.0), rng.uniform(0.3, 1.0)]))]
        es = cma.CMAEvolutionStrategy(th0, 0.15, {"verbose": -9, "seed": int(seed * 1000 + restart), "maxfevals": 40000,
                                                  "tolfun": 1e-12, "tolx": 1e-12})
        while not es.stop() and time.time() - t0 < hours * 3600:
            X = es.ask()
            fs = []
            for x in X:
                f, info = score(np.asarray(x), m)
                fs.append(f)
                if info is not None and (best is None or (info["v"], info["F"]) < (best["v"], best["F"])):
                    best = dict(info, m=m, seed=seed, theta=list(map(float, x)))
                if info is not None and info["v"] == 0.0:
                    fn = os.path.join(out, "VALID_m%d_s%d_F%d.json" % (m, seed, info["F"]))
                    if not os.path.exists(fn):
                        json.dump(dict(b=info["b"].tolist(), theta=list(map(float, x)), m=m), open(fn, "w"))
            es.tell(X, fs)
        restart += 1
        with open(os.path.join(out, "log_m%d_s%d.txt" % (m, seed)), "a") as lg:
            lg.write("%s restart %d: best so far v %.3e F %d S %d U %d\n" % (time.strftime("%H:%M"), restart, best["v"], best["F"], best["S"], best["U"]))
        json.dump(dict(best, b=best["b"].tolist()), open(os.path.join(out, "best_m%d_s%d.json" % (m, seed)), "w"))
    return best["v"], best["F"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out")
    ap.add_argument("--m", type=int, nargs="+", default=[10, 12, 14])
    ap.add_argument("--runs", type=int, default=40); ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--hours", type=float, default=6)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    jobs = [(a.m[i % len(a.m)], 1000 + i, a.hours, a.out) for i in range(a.runs)]
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(run, jobs):
            print(r, flush=True)


if __name__ == "__main__":
    main()
