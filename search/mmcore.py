"""Floating-point evaluation of equilibria of a homogeneous convex polyhedron P = {x : b_i.x <= 1}.

Centre on the centroid G:  a_i = b_i / (1 - b_i.G)  (dual points),  v_k = vertex_k - G.
  face i  is a stable equilibrium   <=>  a_j . a_i < |a_i|^2 for all j != i      (s_i < 0)
  vertex k is an unstable equilibrium <=>  v_l . v_k < |v_k|^2 for all l != k      (t_k < 0)
with margins  s_i = max_j a_j.a_i/|a_i|^2 - 1,   t_k = max_l v_l.v_k/|v_k|^2 - 1.
Mono-monostatic: exactly one s_i < 0 and exactly one t_k < 0 (then no saddle, by Poincare-Hopf).
"""
import numpy as np
from scipy.spatial import ConvexHull, QhullError

BIG = 1e3


def analyse(b):
    """Return dict(ok, G, V (centred, unique), a, s, t) or dict(ok=False, pen=...)."""
    F = len(b)
    try:
        hull = ConvexHull(b)
    except (QhullError, ValueError):
        return dict(ok=False, pen=float(F))
    missing = F - len(hull.vertices)
    eq = hull.equations
    off = eq[:, 3]
    if missing > 0 or (off >= -1e-12).any():
        return dict(ok=False, pen=missing + float(np.clip(off, 0, None).sum()) + 1.0)
    V = -eq[:, :3] / off[:, None]
    try:
        h2 = ConvexHull(V)
    except (QhullError, ValueError):
        return dict(ok=False, pen=1.0)
    tri = V[h2.simplices]
    vol6 = np.abs(np.linalg.det(tri))
    tot = vol6.sum()
    if not np.isfinite(tot) or tot <= 0:
        return dict(ok=False, pen=1.0)
    G = (vol6[:, None] * tri.sum(axis=1)).sum(axis=0) / (4.0 * tot)
    den = 1.0 - b @ G
    if (den <= 1e-12).any():
        return dict(ok=False, pen=1.0)
    a = b / den[:, None]
    M = a @ a.T
    nn = np.diag(M).copy()
    R = M / nn[:, None]
    np.fill_diagonal(R, -np.inf)
    s = R.max(axis=1) - 1.0
    Vc = V - G
    W = Vc @ Vc.T
    ww = np.diag(W).copy()
    T = W / ww[:, None]
    # duplicates of the same vertex (triangulated dual facets) must not count as "other" vertices
    D = np.abs(Vc[:, None, :] - Vc[None, :, :]).max(axis=2) < 1e-9 * np.sqrt(ww.max())
    T[D] = -np.inf
    t = T.max(axis=1) - 1.0
    return dict(ok=True, G=G, V=Vc, a=a, s=s, t=t, root=int(np.argmax(nn)), apex=int(np.argmax(ww)), dup=D)


def counts(r):
    """(S, U): numbers of stable faces and of unstable vertices (duplicate vertex copies merged)."""
    S = int((r["s"] < 0).sum())
    idx = np.where(r["t"] < 0)[0]
    seen = []
    for k in idx:
        if not any(r["dup"][k, j] for j in seen):
            seen.append(k)
    return S, len(seen)


def loss_minmargin(x, F):
    r = analyse(np.asarray(x).reshape(F, 3))
    if not r["ok"]:
        return BIG + r["pen"]
    s = np.delete(r["s"], r["root"])
    t = r["t"][~r["dup"][r["apex"]] & (np.arange(len(r["t"])) != r["apex"])]
    worst = min(s.min(), t.min())
    if worst > 0:
        return -worst
    return -worst + 1e-2 * (np.clip(-s, 0, None).sum() + np.clip(-t, 0, None).sum())


def loss_hinge(x, F, m0=2e-3):
    r = analyse(np.asarray(x).reshape(F, 3))
    if not r["ok"]:
        return BIG + r["pen"]
    s = np.delete(r["s"], r["root"])
    t = r["t"][~r["dup"][r["apex"]] & (np.arange(len(r["t"])) != r["apex"])]
    val = np.clip(m0 - s, 0, None).sum() + np.clip(m0 - t, 0, None).sum()
    if val == 0.0:
        return -min(s.min(), t.min())
    return val
