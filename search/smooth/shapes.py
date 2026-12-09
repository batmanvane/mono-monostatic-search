"""Smooth star-shaped bodies r(w) = exp(sum c_lm Y_lm(w)) on an icosphere mesh, evaluated in batches on the GPU (MLX).

For each body: exact centroid of the mesh, distance rho from the centroid at every mesh vertex, tilt beta between the
vertex normal and the radius, discrete Gauss curvature (angle defect = area in normal space), the critical points of
rho on the mesh (minima = stable points, maxima = unstable points, saddles), edge convexity, and the face-count proxy
  P = sum_v Omega_v / tan^2(max(beta_v, beta0))
over all vertices except the small-tilt regions around the global minimum and maximum of rho (these become the
resting face and the balancing corner of a polyhedron and cost one face or one corner each)."""
import math
import numpy as np
import mlx.core as mx
from scipy.special import sph_harm_y


def icosphere(level):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7),
         (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(level):
        cache, F2 = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = V[a] + V[b]
                V.append(m / np.linalg.norm(m))
                cache[k] = len(V) - 1
            return cache[k]

        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    W = np.array(V)
    T = np.array(F)
    d = np.einsum("ij,ij->i", W[T[:, 0]], np.cross(W[T[:, 1]], W[T[:, 2]]))
    T[d < 0] = T[d < 0][:, [0, 2, 1]]
    return W, T


def real_sh(W, L):
    th = np.arccos(np.clip(W[:, 2], -1, 1))
    ph = np.arctan2(W[:, 1], W[:, 0])
    cols, lm = [], []
    for l in range(L + 1):
        for m in range(-l, l + 1):
            Y = sph_harm_y(l, abs(m), th, ph)
            if m < 0:
                c = math.sqrt(2) * (-1) ** m * Y.imag
            elif m == 0:
                c = Y.real
            else:
                c = math.sqrt(2) * (-1) ** m * Y.real
            cols.append(c)
            lm.append((l, m))
    return np.array(cols).T, lm


def topology(W, T):
    N, M = len(W), len(T)
    vf = [[] for _ in range(N)]
    vc = [[] for _ in range(N)]
    for f, tri in enumerate(T):
        for c, v in enumerate(tri):
            vf[v].append(f)
            vc[v].append(3 * f + c)
    ring = []
    for v in range(N):
        nxt = {}
        for f in vf[v]:
            a, b, c = T[f]
            if v == a:
                nxt[b] = c
            elif v == b:
                nxt[c] = a
            else:
                nxt[a] = b
        start = next(iter(nxt))
        cyc = [start]
        while len(cyc) < len(nxt):
            cyc.append(nxt[cyc[-1]])
        ring.append(cyc)

    def padded(rows, fill, width):
        return np.array([r + [r[-1] if fill is None else fill] * (width - len(r)) for r in rows])

    edges = {}
    for f, (a, b, c) in enumerate(T):
        for (p, q, o) in ((a, b, c), (b, c, a), (c, a, b)):
            edges.setdefault((min(p, q), max(p, q)), []).append((f, o))
    E = np.array([(l[0][0], l[1][1]) for l in edges.values()])  # (face A, opposite vertex of face B)
    return padded(ring, None, 6), padded(vf, M, 6), padded(vc, 3 * M, 6), E


def cross(a, b):
    return mx.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def norm(a):
    return mx.sqrt(mx.sum(a * a, axis=-1))


class Evaluator:
    def __init__(self, level=5, L=8, beta0_deg=5.0, betac_deg=10.0, spread=15, hops=None):
        W, T = icosphere(level)
        Y, self.lm = real_sh(W, L)
        ring, vf, vc, E = topology(W, T)
        self.W_np, self.T_np, self.Y_np = W, T, Y
        self.N, self.M, self.K = len(W), len(T), Y.shape[1]
        f32 = mx.float32
        self.W = mx.array(W, f32)
        self.Yt = mx.array(Y.T, f32)
        self.T0, self.T1, self.T2 = (mx.array(T[:, i]) for i in range(3))
        self.ring, self.vf, self.vc = mx.array(ring), mx.array(vf), mx.array(vc)
        self.tie = mx.array(np.sign(ring - np.arange(len(W))[:, None]).astype(np.float32))[None]
        self.EA, self.EO = mx.array(E[:, 0]), mx.array(E[:, 1])
        self.tb0 = math.tan(math.radians(beta0_deg))
        self.bc = math.radians(betac_deg)
        self.spread = spread
        self.hops = hops if hops is not None else int(3 * 2 ** level)

    def radius(self, c):
        return mx.exp(c @ self.Yt)

    def __call__(self, C, full=False):
        c = mx.array(np.asarray(C, np.float32))
        B = c.shape[0]
        P = self.radius(c)[:, :, None] * self.W[None]
        p0, p1, p2 = mx.take(P, self.T0, axis=1), mx.take(P, self.T1, axis=1), mx.take(P, self.T2, axis=1)
        e1, e2 = p1 - p0, p2 - p0
        cr = cross(e1, e2)
        det = mx.sum(p0 * cross(p1, p2), axis=-1)
        vol6 = mx.sum(det, axis=1)
        G = mx.sum(det[..., None] * (p0 + p1 + p2), axis=1) / (4 * vol6[:, None])
        Q = P - G[:, None, :]
        rho = norm(Q)
        crp = mx.concatenate([cr, mx.zeros((B, 1, 3))], axis=1)
        nv = mx.sum(mx.take(crp, self.vf, axis=1), axis=2)
        nv = nv / norm(nv)[..., None]
        cosb = mx.sum(nv * Q, axis=-1) / rho
        beta = mx.arccos(mx.clip(cosb, -1.0, 1.0))
        # critical points of rho on the mesh
        d = mx.take(rho, self.ring, axis=1) - rho[:, :, None]
        # ties (symmetric shapes, float32) are broken by vertex index, so that every vertex is classified consistently
        s = mx.where(d == 0, self.tie, mx.sign(d))
        d = s
        sr = mx.concatenate([s[..., 1:], s[..., :1]], axis=-1)
        ch = mx.sum((s * sr) < 0, axis=-1)
        idx0 = mx.arange(self.N)[None, :]
        is_min = mx.all(d > 0, axis=-1)
        is_max = mx.all(d < 0, axis=-1)
        # how pronounced the extra critical points are (relative height step to the nearest neighbour), as a graded
        # penalty that tells the search how far it is from having only one minimum and one maximum
        dr = (mx.take(rho, self.ring, axis=1) - rho[:, :, None]) / mx.mean(rho, axis=1)[:, None, None]
        dmin = mx.where(is_min, mx.mean(dr, axis=-1), 0.0)
        dmax = mx.where(is_max, mx.mean(-dr, axis=-1), 0.0)
        depth = mx.sum(dmin, axis=1) - mx.max(dmin, axis=1) + mx.sum(dmax, axis=1) - mx.max(dmax, axis=1)
        # persistence of the extra minima and maxima: bottleneck distance to the global minimum (maximum) by
        # relaxation on the mesh; an extra minimum m has persistence d(m) - rho(m) > 0, which goes to zero exactly
        # when it merges with a saddle. This is the graded measure the search uses to get rid of extra equilibria.
        rn = rho / mx.mean(rho, axis=1)[:, None]
        big = mx.array(1e9, mx.float32)
        dlo = mx.where(idx0 == mx.argmin(rn, axis=1)[:, None], rn, big)
        dhi = mx.where(idx0 == mx.argmax(rn, axis=1)[:, None], -rn, big)
        for _ in range(self.hops):
            dlo = mx.minimum(dlo, mx.maximum(rn, mx.min(mx.take(dlo, self.ring, axis=1), axis=2)))
            dhi = mx.minimum(dhi, mx.maximum(-rn, mx.min(mx.take(dhi, self.ring, axis=1), axis=2)))
        pers = mx.sum(mx.where(is_min, dlo - rn, 0.0), axis=1) + mx.sum(mx.where(is_max, dhi + rn, 0.0), axis=1)
        nmin = mx.sum(is_min, axis=1)
        nmax = mx.sum(is_max, axis=1)
        nsad = mx.sum(mx.maximum(ch // 2 - 1, 0), axis=1)

        # angle defect = discrete Gauss curvature = area in normal space
        def ang(u, v):
            return mx.arccos(mx.clip(mx.sum(u * v, -1) / (norm(u) * norm(v)), -1.0, 1.0))

        a0 = ang(e1, e2)
        a1 = ang(p2 - p1, p0 - p1)
        a2 = ang(p0 - p2, p1 - p2)
        A = mx.stack([a0, a1, a2], axis=-1).reshape(B, 3 * self.M)
        A = mx.concatenate([A, mx.zeros((B, 1))], axis=1)
        omega = 2 * math.pi - mx.sum(mx.take(A, self.vc, axis=1), axis=2)
        # convexity: the opposite vertex of the neighbouring triangle must lie below the plane of each triangle
        crA = mx.take(cr, self.EA, axis=1)
        nA = crA / norm(crA)[..., None]
        q = mx.take(P, self.EO, axis=1)
        pA = mx.take(p0, self.EA, axis=1)
        scale = mx.mean(rho, axis=1)
        viol = mx.maximum(mx.sum((q - pA) * nA, axis=-1) / scale[:, None], 0.0)
        conv = mx.sum(viol, axis=1)
        # small-tilt region around the global maximum of rho (it becomes the one balancing corner), grown by label
        # propagation for at most `spread` mesh steps; the resting side needs no exclusion, since a flat region has
        # no area in normal space
        small = (beta < self.bc).astype(mx.float32)
        imax = mx.argmax(rho, axis=1)
        idx = mx.arange(self.N)[None, :]
        lab = (idx == imax[:, None]).astype(mx.float32)
        for _ in range(self.spread):
            lab = mx.maximum(lab, mx.max(mx.take(lab, self.ring, axis=1), axis=2) * small)
        keep = 1.0 - lab
        tb = mx.maximum(mx.tan(beta), self.tb0)
        proxy = mx.sum(keep * mx.maximum(omega, 0.0) / (tb * tb), axis=1)
        out = dict(proxy=proxy, nmin=nmin, nmax=nmax, nsad=nsad, conv=conv, depth=depth, pers=pers,
                   hratio=mx.max(rho, axis=1) / mx.min(rho, axis=1))
        if full:
            out.update(P=P, G=G, rho=rho, beta=beta, omega=omega, keep=keep, is_min=is_min, is_max=is_max)
        mx.eval(*out.values())
        return {k: np.array(v) for k, v in out.items()}
