"""Fixed-tree feasibility for hexahedra: for a combinatorial type and a choice of witnesses (a rooted tree on the
faces and/or a rooted tree on the vertices), maximise the smallest margin over the 6 planes.

Body {x : b_i.x <= 1}.  Centred on the homogeneous centroid G:  a_i = b_i / (1 - b_i.G),  v_k = vertex_k - G.
  face i tips towards its parent q   <=>  a_q.a_i / |a_i|^2 - 1 > 0
  vertex k is shadowed by parent p   <=>  v_p.v_k / |v_k|^2 - 1 > 0
A mono-monostatic body of the type satisfies all 5 + 7 conditions for some pair of trees (acyclic because the
distance of the faces decreases and that of the vertices increases along them).  value > 0 means: feasible.
"""
import itertools, os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

F = 6
TYPES = {
    # reference vertex list: the three faces through each vertex
    "cube": [(i, j, k) for i in (0, 1) for j in (2, 3) for k in (4, 5)],
    # faces with 3,3,4,4,5,5 vertices (found by cases6.py from random planes, relabelled below at import)
    "wedge": None,
}


def hull_triples(b):
    try:
        hull = ConvexHull(b)
    except Exception:
        return None
    if len(hull.vertices) < len(b) or (hull.equations[:, 3] >= -1e-9).any():
        return None
    trip = sorted(tuple(sorted(int(x) for x in s)) for s in hull.simplices)
    return trip if len(trip) == 2 * len(b) - 4 and len(set(trip)) == len(trip) else None


def _find_wedge():
    rng = np.random.default_rng(7)
    while True:
        n = rng.normal(size=(6, 3)); n /= np.linalg.norm(n, axis=1, keepdims=True)
        trip = hull_triples(n / rng.uniform(0.7, 1.4, size=(6, 1)))
        if trip and tuple(sorted(sum(f in t for t in trip) for f in range(6))) == (3, 3, 4, 4, 5, 5):
            return trip


TYPES["wedge"] = _find_wedge()


class Type:
    def __init__(self, name):
        self.name = name
        self.trip = [tuple(sorted(t)) for t in TYPES[name]]
        self.V = len(self.trip)
        self.tripset = set(self.trip)
        self.edges = sorted((i, j) for i, j in itertools.combinations(range(self.V), 2)
                            if len(set(self.trip[i]) & set(self.trip[j])) == 2)
        self.eface = {e: tuple(sorted(set(self.trip[e[0]]) & set(self.trip[e[1]]))) for e in self.edges}
        self.fedges = sorted(set(self.eface.values()))            # dual edges (pairs of adjacent faces)
        tri = []
        for f in range(F):
            idx = [k for k in range(self.V) if f in self.trip[k]]
            order = [idx[0]]
            while len(order) < len(idx):
                cur = order[-1]
                order.append([k for k in idx if k not in order and len(set(self.trip[k]) & set(self.trip[cur])) == 2][0])
            tri += [(order[0], order[i], order[i + 1]) for i in range(1, len(order) - 1)]
        self.tri = np.array(tri)
        self.triparr = np.array(self.trip)
        # validity pairs (plane j, vertex k) with j not through k
        self.vj = np.array([j for k in range(self.V) for j in range(F) if j not in self.trip[k]])
        self.vk = np.array([k for k in range(self.V) for j in range(F) if j not in self.trip[k]])
        es = set(self.edges)
        self.autos = [p for p in itertools.permutations(range(self.V))
                      if all(tuple(sorted((p[i], p[j]))) in es for i, j in self.edges)]
        self.fautos = []
        for p in self.autos:
            m = {}
            for f in range(F):
                vs = frozenset(p[k] for k in range(self.V) if f in self.trip[k])
                m[f] = [h for h in range(F) if frozenset(k for k in range(self.V) if h in self.trip[k]) == vs][0]
            self.fautos.append(m)

    # ---- labelled random bodies of this type -------------------------------------------------------------
    def relabel(self, b):
        trip = hull_triples(b)
        if trip is None:
            return None
        for perm in itertools.permutations(range(F)):
            if {tuple(sorted(perm[f] for f in t)) for t in trip} == self.tripset:
                out = np.empty_like(b)
                for f in range(F):
                    out[perm[f]] = b[f]
                return out
        return None

    def base_pool(self, n, rng):
        pool = []
        while len(pool) < n:
            nrm = rng.normal(size=(F, 3)); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
            b = self.relabel(nrm / rng.uniform(0.6, 1.6, size=(F, 1)))
            if b is not None:
                pool.append(b)
        return pool

    # ---- cases ---------------------------------------------------------------------------------------------
    def spanning_trees(self, nodes, edges):
        out = []
        for sub in itertools.combinations(edges, nodes - 1):
            comp = list(range(nodes))
            def find(x):
                while comp[x] != x:
                    x = comp[x]
                return x
            ok = True
            for i, j in sub:
                a, c = find(i), find(j)
                if a == c:
                    ok = False; break
                comp[a] = c
            if ok:
                out.append(frozenset(sub))
        return out

    @staticmethod
    def parents(nodes, tree, root):
        adj = {x: [] for x in range(nodes)}
        for i, j in tree:
            adj[i].append(j); adj[j].append(i)
        par = {root: -1}; stack = [root]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if y not in par:
                    par[y] = x; stack.append(y)
        return [par[x] for x in range(nodes)]

    def cases(self, kind):
        """kind: 'pair' (vertex tree + its cotree on the faces), 'faces' (face tree only), 'verts' (vertex tree only).
        Returns representatives up to the symmetries of the type: list of (face_parent or None, vertex_parent or None)."""
        seen = set(); reps = []
        if kind in ("pair", "verts"):
            vtrees = self.spanning_trees(self.V, self.edges)
            roots_f = range(F) if kind == "pair" else [None]
            for T in vtrees:
                for rv in range(self.V):
                    for rf in roots_f:
                        if (T, rv, rf) in seen:
                            continue
                        for p, fp in zip(self.autos, self.fautos):
                            seen.add((frozenset(tuple(sorted((p[i], p[j]))) for i, j in T), p[rv], None if rf is None else fp[rf]))
                        vp = self.parents(self.V, T, rv)
                        fpar = None
                        if kind == "pair":
                            cot = [self.eface[e] for e in self.edges if e not in T]
                            fpar = self.parents(F, cot, rf)
                        reps.append((fpar, vp))
        else:
            ftrees = self.spanning_trees(F, self.fedges)
            for T in ftrees:
                for rf in range(F):
                    if (T, rf) in seen:
                        continue
                    for fp in self.fautos:
                        seen.add((frozenset(tuple(sorted((fp[i], fp[j]))) for i, j in T), fp[rf]))
                    reps.append((self.parents(F, T, rf), None))
        return reps


# ---- smooth geometry (JAX) ---------------------------------------------------------------------------------
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


def _all(bflat, trip, tri, fq, vp, vj, vk):
    b = bflat.reshape(F, 3)
    A = b[trip]
    V = jnp.linalg.solve(A, jnp.ones((A.shape[0], 3, 1)))[..., 0]
    T = V[tri]
    d = jnp.abs(jnp.linalg.det(T))
    G = (d[:, None] * T.sum(axis=1)).sum(axis=0) / (4.0 * d.sum())
    a = b / (1.0 - b @ G)[:, None]
    Vc = V - G
    nn = (a * a).sum(axis=1); ww = (Vc * Vc).sum(axis=1)
    s = (a[fq] * a).sum(axis=1) / nn - 1.0            # 6 (entry of the root is unused)
    t = (Vc[vp] * Vc).sum(axis=1) / ww - 1.0          # V (entry of the root is unused)
    valid = 1.0 - (b[vj] * V[vk]).sum(axis=1)         # > 0: the vertex is strictly inside the other planes
    slender = jnp.max(ww) * jnp.max(nn)               # (R_max / h_min)^2
    return jnp.concatenate([s, t, valid, jnp.array([slender, (b * b).sum()])])


_all_jit = jax.jit(_all)
_jac_jit = jax.jit(jax.jacfwd(_all))


def solve_case(tp, fpar, vpar, starts, cap, maxiter=250):
    """Maximise the smallest margin of the case, with R_max/h_min <= cap.  Returns list of (value, b) per start."""
    nV = tp.V
    fq = np.array([q if (fpar is not None and q >= 0) else i for i, q in enumerate(fpar or [-1] * F)])
    vp = np.array([p if (vpar is not None and p >= 0) else k for k, p in enumerate(vpar or [-1] * nV)])
    rows = ([i for i in range(F) if fpar is not None and fpar[i] >= 0] +
            [F + k for k in range(nV) if vpar is not None and vpar[k] >= 0])
    rows = np.array(rows); nval = len(tp.vj)
    args = (tp.triparr, tp.tri, fq, vp, tp.vj, tp.vk)
    cache = {}

    def ev(x):
        key = x[:18].tobytes()
        if cache.get("k") != key:
            cache["k"] = key
            cache["f"] = np.asarray(_all_jit(jnp.asarray(x[:18]), *args))
            cache["J"] = np.asarray(_jac_jit(jnp.asarray(x[:18]), *args))
        return cache["f"], cache["J"]

    out = []
    for b0 in starts:
        f0 = np.asarray(_all_jit(jnp.asarray(b0.ravel()), *args))
        scale = f0[-1]
        x0 = np.concatenate([b0.ravel(), [f0[rows].min()]])

        def cons(x):
            f, _ = ev(x)
            return np.concatenate([f[rows] - x[18], f[F + nV:F + nV + nval] - 1e-9, [1.0 - f[-2] / cap ** 2]])

        def cons_jac(x):
            _, J = ev(x)
            top = np.hstack([J[rows], -np.ones((len(rows), 1))])
            mid = np.hstack([J[F + nV:F + nV + nval], np.zeros((nval, 1))])
            bot = np.hstack([-J[-2:-1] / cap ** 2, np.zeros((1, 1))])
            return np.vstack([top, mid, bot])

        def eq(x):
            f, _ = ev(x)
            return np.array([f[-1] / scale - 1.0])

        def eq_jac(x):
            _, J = ev(x)
            return np.hstack([J[-1:] / scale, np.zeros((1, 1))])

        try:
            r = minimize(lambda x: -x[18], x0, jac=lambda x: np.concatenate([np.zeros(18), [-1.0]]), method="SLSQP",
                         constraints=[dict(type="ineq", fun=cons, jac=cons_jac), dict(type="eq", fun=eq, jac=eq_jac)],
                         options=dict(maxiter=maxiter, ftol=1e-13))
            xb = r.x
        except Exception:
            xb = x0
        f = np.asarray(_all_jit(jnp.asarray(xb[:18]), *args))
        ok = np.all(np.isfinite(f)) and f[F + nV:F + nV + nval].min() > 0 and f[-2] <= cap ** 2 * 1.001
        if not ok:
            xb = x0; f = f0
            if not (f[F + nV:F + nV + nval].min() > 0):
                continue
        out.append((float(f[rows].min()), xb[:18].reshape(F, 3).copy(), float(np.sqrt(f[-2]))))
    return out


def random_starts(tp, pool, n, cap, rng):
    """Bodies of the type: a base body under a random linear stretch (affine maps keep the type)."""
    starts = []
    tries = 0
    while len(starts) < n and tries < 50 * n:
        tries += 1
        b = pool[rng.integers(len(pool))]
        kind = rng.integers(3)
        lam = np.ones(3)
        top = min(cap, 600.0) ** 0.9
        if kind == 1:
            lam[0] = np.exp(rng.uniform(0, np.log(top)))                      # needle
        elif kind == 2:
            lam[:2] = np.exp(rng.uniform(0, np.log(top), size=2))             # plate
        else:
            lam = np.exp(rng.uniform(0, np.log(3.0), size=3))
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        M = Q @ np.diag(lam) @ Q.T                                            # x -> M x, planes b -> M^-T b
        bb = b @ np.linalg.inv(M)
        f = np.asarray(_all_jit(jnp.asarray(bb.ravel()), tp.triparr, tp.tri, np.arange(F), np.arange(tp.V), tp.vj, tp.vk))
        if np.all(np.isfinite(f)) and f[F + tp.V:-2].min() > 1e-7 and f[-2] < cap ** 2:
            starts.append(bb)
    return starts
