"""Weg 3: batched evaluation of polyhedra {x : b_i . x <= 1} on the GPU (MLX, float32).

Every triple of planes is intersected; a triple is a vertex if its point satisfies all other half-spaces. From the
vertices: edges (the two vertices on each line of two planes), faces, face areas and area centroids (fan from the face
centre), volume and centroid of the solid (pyramids from the origin), then the equilibrium margins with respect to the
centroid:
  face i is not a resting face iff a_j . a_i > |a_i|^2 for some face j     (a = b recentred on the centroid)
  vertex k is not a balancing point iff v_l . v_k > |v_k|^2 for an edge neighbour l
Assumes simple polytopes (exactly three planes per vertex), which holds for generic plane sets. Float32: good for the
search, not for the final certificate (that stays on the CPU in float64 and then in exact arithmetic)."""
import itertools
import math
import numpy as np
import mlx.core as mx


class PolyEvaluator:
    def __init__(self, F, tol=2e-5):
        self.F = F
        tri = np.array(list(itertools.combinations(range(F), 3)), dtype=np.int32)
        self.T = len(tri)
        tid = {tuple(t): n for n, t in enumerate(tri.tolist())}
        pairs = np.array(list(itertools.combinations(range(F), 2)), dtype=np.int32)
        pid = {tuple(p): n for n, p in enumerate(pairs.tolist())}
        p2t = np.zeros((len(pairs), F - 2), dtype=np.int32)
        for n, (i, j) in enumerate(pairs.tolist()):
            ks = [k for k in range(F) if k != i and k != j]
            p2t[n] = [tid[tuple(sorted((i, j, k)))] for k in ks]
        t2p = np.array([[pid[(a, b)], pid[(a, c)], pid[(b, c)]] for a, b, c in tri.tolist()], dtype=np.int32)
        f2t = np.zeros((F, (F - 1) * (F - 2) // 2), dtype=np.int32)
        for i in range(F):
            f2t[i] = [tid[tuple(sorted((i, j, k)))] for j, k in itertools.combinations([x for x in range(F) if x != i], 2)]
        inc1 = np.zeros((len(pairs), F), np.float32); inc1[np.arange(len(pairs)), pairs[:, 0]] = 1
        inc2 = np.zeros((len(pairs), F), np.float32); inc2[np.arange(len(pairs)), pairs[:, 1]] = 1
        self.tri, self.pairs = tri, pairs
        self.TRI = mx.array(tri); self.P2T = mx.array(p2t); self.T2P = mx.array(t2p); self.F2T = mx.array(f2t)
        self.P0, self.P1 = mx.array(pairs[:, 0]), mx.array(pairs[:, 1])
        self.INC1, self.INC2 = mx.array(inc1), mx.array(inc2)
        self.tol = tol

    @staticmethod
    def _cross(a, b):
        return mx.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                         a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)

    def __call__(self, Bnp, m0=1e-4, full=False):
        b = mx.array(np.asarray(Bnp, np.float32))              # (B, F, 3)
        Bn = b.shape[0]
        r1 = mx.take(b, self.TRI[:, 0], axis=1); r2 = mx.take(b, self.TRI[:, 1], axis=1); r3 = mx.take(b, self.TRI[:, 2], axis=1)
        c23 = self._cross(r2, r3)
        det = mx.sum(r1 * c23, axis=-1)
        num = c23 + self._cross(r3, r1) + self._cross(r1, r2)
        ok_det = mx.abs(det) > 1e-9
        X = num / mx.where(ok_det, det, 1.0)[..., None]        # (B, T, 3)
        D = X @ mx.transpose(b, (0, 2, 1))                       # (B, T, F)
        feas = (mx.max(D, axis=-1) <= 1.0 + self.tol) & ok_det
        fm = feas.astype(mx.float32)
        # edges: the feasible triples on each line of two planes (0 or 2 of them for a simple polytope)
        pm = mx.take(fm, self.P2T, axis=1)                      # (B, Pp, F-2)
        pcount = mx.sum(pm, axis=-1)
        order = mx.argsort(-pm, axis=-1)[..., :2]
        ends = mx.take_along_axis(mx.broadcast_to(self.P2T[None], pm.shape), order, axis=-1)   # (B, Pp, 2) triple ids
        degenerate = mx.sum((pcount != 0) & (pcount != 2), axis=1)
        # faces: centre = mean of its vertices
        ff = mx.take(fm, self.F2T, axis=1)                      # (B, F, C)
        nv = mx.sum(ff, axis=-1)
        Xf = mx.take(X, self.F2T.reshape(-1), axis=1).reshape(Bn, self.F, -1, 3)
        cen = mx.sum(Xf * ff[..., None], axis=2) / mx.maximum(nv, 1.0)[..., None]
        present = nv >= 3
        # fan triangles (face centre, edge) for both faces of every edge
        e_ok = (pcount == 2).astype(mx.float32)
        idx = ends.reshape(Bn, -1)
        V1 = mx.take_along_axis(X, mx.broadcast_to(idx[..., None], idx.shape + (3,)), axis=1).reshape(Bn, -1, 2, 3)
        v1, v2 = V1[:, :, 0], V1[:, :, 1]
        out = {}
        area = mx.zeros((Bn, self.F)); mom = mx.zeros((Bn, self.F, 3))
        for P, INC in ((self.P0, self.INC1), (self.P1, self.INC2)):
            c = mx.take(cen, P, axis=1)
            ar = 0.5 * mx.sqrt(mx.sum(self._cross(v1 - c, v2 - c) ** 2, axis=-1)) * e_ok
            ce = (c + v1 + v2) / 3.0
            area = area + ar @ INC
            mom = mom + mx.stack([(ar * ce[..., q]) @ INC for q in range(3)], axis=-1)
        cbar = mom / mx.maximum(area, 1e-30)[..., None]
        h = 1.0 / mx.sqrt(mx.sum(b * b, axis=-1))
        w = h * area / 3.0
        vol = mx.sum(w, axis=1)
        G = mx.sum(w[..., None] * 0.75 * cbar, axis=1) / vol[:, None]
        # equilibrium margins about G
        den = 1.0 - mx.sum(b * G[:, None, :], axis=-1)
        inside = mx.min(mx.where(present, den, 1.0), axis=1) > 1e-6
        a = b / mx.where(den > 1e-9, den, 1.0)[..., None]
        aa = mx.sum(a * a, axis=-1)
        R = (a @ mx.transpose(a, (0, 2, 1))) / aa[..., None]
        eye = mx.eye(self.F)[None] > 0
        R = mx.where(eye | ~present[:, None, :], -1e9, R)
        s = mx.max(R, axis=-1) - 1.0                            # face margins (free)
        v = X - G[:, None, :]
        vv = mx.sum(v * v, axis=-1)
        # neighbours of a vertex: the other end of each of its three edges
        tp = mx.broadcast_to(self.T2P[None], (Bn, self.T, 3))
        e3 = mx.take_along_axis(ends, tp.reshape(Bn, -1)[..., None] * 0 + 0, axis=1) if False else None
        endsf = ends.reshape(Bn, -1)                             # (B, 2*Pp)
        nb0 = mx.take_along_axis(endsf, (tp * 2).reshape(Bn, -1), axis=1).reshape(Bn, self.T, 3)
        nb1 = mx.take_along_axis(endsf, (tp * 2 + 1).reshape(Bn, -1), axis=1).reshape(Bn, self.T, 3)
        tid = mx.arange(self.T)[None, :, None]
        nb = mx.where(nb0 == tid, nb1, nb0)
        vn = mx.take_along_axis(v, mx.broadcast_to(nb.reshape(Bn, -1)[..., None], (Bn, self.T * 3, 3)), axis=1).reshape(Bn, self.T, 3, 3)
        tm = mx.max(mx.sum(vn * v[:, :, None, :], axis=-1), axis=-1) / mx.maximum(vv, 1e-30) - 1.0
        tm = mx.where(feas, tm, 1e9)
        sface = mx.where(present, s, 1e9)
        root = mx.argmax(mx.where(present, aa, -1.0), axis=1)
        apex = mx.argmax(mx.where(feas, vv, -1.0), axis=1)
        fmask = present & (mx.arange(self.F)[None] != root[:, None])
        vmask = feas & (mx.arange(self.T)[None] != apex[:, None])
        worst = mx.minimum(mx.min(mx.where(fmask, s, 1e9), axis=1), mx.min(mx.where(vmask, tm, 1e9), axis=1))
        viol = mx.sum(mx.where(fmask, mx.maximum(m0 - s, 0.0), 0.0), axis=1) + mx.sum(mx.where(vmask, mx.maximum(m0 - tm, 0.0), 0.0), axis=1)
        S = mx.sum(mx.where(present, s < 0, False), axis=1)
        U = mx.sum(mx.where(feas, tm < 0, False), axis=1)
        valid = inside & (degenerate == 0) & (vol > 0)
        out = dict(nfaces=mx.sum(present, axis=1), nverts=mx.sum(fm, axis=1), S=S, U=U, worst=worst, viol=viol,
                   valid=valid, degenerate=degenerate, vol=vol)
        if full:
            out.update(G=G, X=X, feas=feas, s=s, tm=tm, root=root, apex=apex)
        mx.eval(*out.values())
        return {k: np.array(x) for k, x in out.items()}
