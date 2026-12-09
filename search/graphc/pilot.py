"""Pilot for a rigorous exclusion: cube-type hexahedra, 'faces only' case 49, weakened centroid (all 8 decompositions).

Parametrisation (covers every labelled cube-type body exactly once up to similarity, reflections included):
  vertex v024 at the origin, face 0 is the plane z = 0 with the body in z >= 0, the edge v024->v034 on the +x axis,
  the edge v024->v025 in the xy-plane with y > 0, and v124 at height z = 1 (scale).  With
      x = (c, k4, u, p1, q1, p3, q3, r3, p5, q5, r5)
  the six planes N_i . y <= D_i are
      N0 = (0, 0, -1)          D0 = 0         (face 0, z >= 0)
      N4 = (0, -1, k4)         D4 = 0         (face 4 contains the x axis)
      N2 = (-1, c, u - c k4)   D2 = 0         (face 2 contains e3 = (c, 1, 0) and e1 = (u, k4, 1))
      N1 = (p1, q1, 1 - u p1 - k4 q1)   D1 = 1   (face 1 through v124 = e1)
      N3 = (p3, q3, r3)        D3 = 1
      N5 = (p5, q5, r5)        D5 = 1
  11 free parameters, all entering rationally.  A parameter point is a valid body iff the 8 vertices (Cramer's rule
  on the triples (i, j, k), i in {0,1}, j in {2,3}, k in {4,5}) lie strictly inside the 3 planes not through them.

Case 49 (faces only): face 0 is the stable one, and face i tips over its edge with face parent(i):
      parent = [-1, 5, 0, 1, 0, 2]
  i.e. the foot of the reference point G on plane i lies strictly outside the half-space of plane parent(i).
Weakened centroid: for each of the 8 vertices v, G lies in the convex hull of the centroids of the 6 tetrahedra
  (v, triangle) over the fan triangles of the 3 faces not containing v (necessary for the true centroid).

Certificate for a box (Farkas): mu_e >= 0 (sum 1) and w_d (d = 0..6) fixed numbers, w_7 := sum_e mu_e alpha_e - sum w_d.
  With dist_e(G) = alpha_e . G + beta_e (signed distance of the foot beyond the parent plane) and
  s_d = max_j w_d . c_dj  >=  w_d . G  for G in hull_d, any admissible G gives  0 <= sum_e mu_e dist_e(G) <= Phi with
      Phi = sum_e mu_e beta_e + sum_d max_j w_d . c_dj .
  Phi < 0 over the whole box (outward-rounded interval arithmetic) proves: no body in the box satisfies the case.
"""
import itertools, json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
F = 6
TRIP = [(i, j, k) for i in (0, 1) for j in (2, 3) for k in (4, 5)]
PARENT = [-1, 5, 0, 1, 0, 2]
EDGES = [(i, q) for i, q in enumerate(PARENT) if q >= 0]          # (face, parent)
NONINC = [[l for l in range(F) if l not in t] for t in TRIP]      # planes not through each vertex


def _faces_and_tets():
    tri = []
    tri_face = []
    for f in range(F):
        idx = [k for k in range(8) if f in TRIP[k]]
        order = [idx[0]]
        while len(order) < len(idx):
            cur = order[-1]
            order.append([k for k in idx if k not in order and len(set(TRIP[k]) & set(TRIP[cur])) == 2][0])
        for i in range(1, len(order) - 1):
            tri.append((order[0], order[i], order[i + 1])); tri_face.append(f)
    tets = [[(v,) + t for t, f in zip(tri, tri_face) if f not in TRIP[v]] for v in range(8)]
    return tri, np.array(tets)


TRI, TETS = _faces_and_tets()              # TETS: 8 decompositions x 6 tetrahedra x 4 vertex indices


# ---------------------------------------------------------------------------------------------------------------
# point evaluation (float)
def planes(x):
    c, k4, u, p1, q1, p3, q3, r3, p5, q5, r5 = x
    N = np.array([[0.0, 0.0, -1.0], [p1, q1, 1.0 - u * p1 - k4 * q1], [-1.0, c, u - c * k4],
                  [p3, q3, r3], [0.0, -1.0, k4], [p5, q5, r5]])
    D = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    return N, D


def vertices(N, D):
    V = np.zeros((8, 3))
    for k, (i, j, l) in enumerate(TRIP):
        V[k] = np.linalg.solve(N[[i, j, l]], D[[i, j, l]])
    return V


def valid_slack(N, D, V):
    """smallest of D_l - N_l . v over vertices and the planes not through them (> 0: valid body)."""
    return min(D[l] - N[l] @ V[k] for k in range(8) for l in NONINC[k])


def tipping(N, D):
    """alpha (E x 3), beta (E): signed distance of the foot of G on plane i beyond plane q = alpha . G + beta."""
    al, be = [], []
    for i, q in EDGES:
        ni2 = N[i] @ N[i]; nq = math.sqrt(N[q] @ N[q]); s = ni2 * nq
        al.append((ni2 * N[q] - (N[q] @ N[i]) * N[i]) / s)
        be.append((D[i] * (N[q] @ N[i]) - D[q] * ni2) / s)
    return np.array(al), np.array(be)


def true_centroid(V):
    P = V[TETS[0]]
    vol = np.abs(np.linalg.det(P[:, 1:] - P[:, :1]))
    return (vol[:, None] * P.mean(axis=1)).sum(axis=0) / vol.sum()


def slenderness(N, D, V):
    G = true_centroid(V)
    h = (D - N @ G) / np.linalg.norm(N, axis=1)
    return float(np.linalg.norm(V - G, axis=1).max() / h.min())


def certificate(x, relax=0.5):
    """LP at a point: Phi* = max over G in Q of min_e dist_e(G) (by duality); returns (Phi*, mu, w) with a
    certificate whose w is small in L1 among those with Phi <= relax * Phi*."""
    from scipy.optimize import linprog
    N, D = planes(x); V = vertices(N, D)
    al, be = tipping(N, D)
    C = V[TETS].mean(axis=2)                      # 8 x 6 x 3
    E = len(EDGES); nmu, nw, ns = E, 24, 8
    n = nmu + nw + ns
    A_ub = []; b_ub = []
    for d in range(8):
        for j in range(6):
            row = np.zeros(n); row[nmu + 3 * d:nmu + 3 * d + 3] = C[d, j]; row[nmu + nw + d] = -1.0
            A_ub.append(row); b_ub.append(0.0)
    A_eq = np.zeros((4, n)); b_eq = np.zeros(4)
    for k in range(3):
        for d in range(8):
            A_eq[k, nmu + 3 * d + k] = 1.0
        A_eq[k, :nmu] = -al[:, k]
    A_eq[3, :nmu] = 1.0; b_eq[3] = 1.0
    bounds = [(0, None)] * nmu + [(None, None)] * (nw + ns)
    cost = np.concatenate([be, np.zeros(nw), np.ones(ns)])
    r = linprog(cost, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if r.status != 0:
        return None
    phi = r.fun
    if phi >= 0 or relax is None:
        return phi, r.x[:nmu], r.x[nmu:nmu + nw].reshape(8, 3)
    # second stage: small |w| (robust certificate) with value <= relax * phi; variables + |w| splitting
    n2 = n + nw
    A2 = [np.concatenate([row, np.zeros(nw)]) for row in A_ub]; b2 = list(b_ub)
    row = np.concatenate([cost, np.zeros(nw)]); A2.append(row); b2.append(relax * phi)
    for t in range(nw):                            # |w_t| <= z_t
        r1 = np.zeros(n2); r1[nmu + t] = 1; r1[n + t] = -1; A2.append(r1); b2.append(0.0)
        r2 = np.zeros(n2); r2[nmu + t] = -1; r2[n + t] = -1; A2.append(r2); b2.append(0.0)
    Aeq2 = np.hstack([A_eq, np.zeros((4, nw))])
    cost2 = np.concatenate([np.zeros(n), np.ones(nw)])
    r2 = linprog(cost2, A_ub=np.array(A2), b_ub=b2, A_eq=Aeq2, b_eq=b_eq, bounds=bounds + [(0, None)] * nw, method="highs")
    if r2.status != 0:
        return phi, r.x[:nmu], r.x[nmu:nmu + nw].reshape(8, 3)
    return phi, r2.x[:nmu], r2.x[nmu:nmu + nw].reshape(8, 3)


def from_b(b):
    """parameters x of the body {b_i . y <= 1} (cube-type labelling as TRIP); also checks the round trip."""
    N = np.array(b, float); D = np.ones(F)
    V = vertices(N, D)
    o = V[0].copy()
    D = D - N @ o; V = V - o                      # v024 at the origin
    e2 = V[2] / np.linalg.norm(V[2])              # v034
    e3 = V[1] - (V[1] @ e2) * e2; e3 /= np.linalg.norm(e3)
    e1 = np.cross(e2, e3)
    R = np.array([e2, e3, e1])                    # rows: new axes
    V = V @ R.T; N = N @ R.T
    if V[4, 2] < 0:                               # reflect so that v124 has z > 0
        V[:, 2] *= -1; N[:, 2] *= -1
    s = 1.0 / V[4, 2]
    V = V * s; D = D * s
    c = V[1, 0] / V[1, 1]; u, k4 = V[4, 0], V[4, 1]
    m = [N[i] / D[i] for i in (1, 3, 5)]
    x = np.array([c, k4, u, m[0][0], m[0][1], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2]])
    N2, D2 = planes(x); V2 = vertices(N2, D2)
    assert np.allclose(V2, V, atol=1e-8 * np.abs(V).max()), "round trip failed"
    return x


# ---------------------------------------------------------------------------------------------------------------
# outward-rounded interval arithmetic, vectorised over K boxes (IEEE +,-,*,/ and sqrt are correctly rounded)
_INF = np.inf


def _dn(a):
    return np.nextafter(a, -_INF)


def _up(a):
    return np.nextafter(a, _INF)


class Iv:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        self.lo = lo; self.hi = lo if hi is None else hi

    @staticmethod
    def c(v):
        return v if isinstance(v, Iv) else Iv(np.float64(v))

    def __add__(self, o):
        o = Iv.c(o); return Iv(_dn(self.lo + o.lo), _up(self.hi + o.hi))
    __radd__ = __add__

    def __sub__(self, o):
        o = Iv.c(o); return Iv(_dn(self.lo - o.hi), _up(self.hi - o.lo))

    def __rsub__(self, o):
        return Iv.c(o) - self

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __mul__(self, o):
        o = Iv.c(o)
        a, b, c, d = self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi
        return Iv(_dn(np.minimum(np.minimum(a, b), np.minimum(c, d))), _up(np.maximum(np.maximum(a, b), np.maximum(c, d))))
    __rmul__ = __mul__

    def recip(self):
        ok = (self.lo > 0) | (self.hi < 0)
        lo = np.where(ok, _dn(1.0 / np.where(ok, self.hi, 1.0)), np.nan)
        hi = np.where(ok, _up(1.0 / np.where(ok, self.lo, 1.0)), np.nan)
        return Iv(lo, hi)

    def sqrt(self):
        return Iv(_dn(np.sqrt(np.maximum(self.lo, 0.0))), _up(np.sqrt(np.maximum(self.hi, 0.0))))


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def check_boxes(lo, hi, mu, w):
    """lo, hi: K x 11 box bounds; mu: K x E; w: K x 8 x 3 (w[:,7] is recomputed).  Returns per box
    status: 1 certified (Phi < 0), 2 excluded (no valid body: some vertex strictly outside some plane), 0 undecided,
    and the upper bound of Phi."""
    X = [Iv(lo[:, k], hi[:, k]) for k in range(11)]
    c, k4, u, p1, q1, p3, q3, r3, p5, q5, r5 = X
    one = Iv(np.ones(len(lo))); zero = Iv(np.zeros(len(lo)))
    N = [[zero, zero, -one], [p1, q1, 1.0 - u * p1 - k4 * q1], [-one, c, u - c * k4], [p3, q3, r3], [zero, -one, k4], [p5, q5, r5]]
    Dv = [0, 1, 0, 1, 0, 1]
    V = []
    for (i, j, l) in TRIP:
        det = _dot(N[i], _cross(N[j], N[l]))
        num = [zero, zero, zero]
        for dd, (a, b_) in ((Dv[i], (N[j], N[l])), (Dv[j], (N[l], N[i])), (Dv[l], (N[i], N[j]))):
            if dd:
                cr = _cross(a, b_); num = [num[t] + cr[t] for t in range(3)]
        rd = det.recip()
        V.append([num[t] * rd for t in range(3)])
    # exclusion: some vertex strictly outside a plane not through it -> no valid body in the box
    excl = np.zeros(len(lo), bool)
    for k in range(8):
        for l in NONINC[k]:
            g = _dot(N[l], V[k]) - Dv[l]          # valid needs g < 0
            excl |= (g.lo > 0)
    # tipping coefficients (normalised: signed distances)
    al, be = [], []
    for i, q in EDGES:
        ni2 = _dot(N[i], N[i]); nqi = _dot(N[q], N[i]); s = (ni2 * _dot(N[q], N[q]).sqrt()).recip()
        al.append([(ni2 * N[q][t] - nqi * N[i][t]) * s for t in range(3)])
        be.append((Dv[i] * nqi - Dv[q] * ni2) * s)
    # Phi
    phi = zero
    for e in range(len(EDGES)):
        phi = phi + be[e] * Iv(mu[:, e])
    w7 = [zero, zero, zero]
    for t in range(3):
        acc = zero
        for e in range(len(EDGES)):
            acc = acc + al[e][t] * Iv(mu[:, e])
        for d in range(7):
            acc = acc - Iv(w[:, d, t])
        w7[t] = acc
    for d in range(8):
        wd = w7 if d == 7 else [Iv(w[:, d, t]) for t in range(3)]
        best = None
        for j in range(6):
            a_, b_, c_, d_ = (V[v] for v in TETS[d, j])
            cen = [(a_[t] + b_[t] + c_[t] + d_[t]) * 0.25 for t in range(3)]
            val = _dot(wd, cen).hi
            best = val if best is None else np.maximum(best, val)
        phi = Iv(phi.lo, _up(phi.hi + best))
    ub = phi.hi
    status = np.where(excl, 2, np.where(ub < 0, 1, 0))
    return status, ub


# ---------------------------------------------------------------------------------------------------------------
# generic planes: body {N_i . y <= 1} with the origin inside (b-representation), used for local measurements
def certificate_b(b, relax=0.5):
    N = np.asarray(b, float); D = np.ones(F)
    V = vertices(N, D)
    return _cert_from(N, D, V, relax)


def _cert_from(N, D, V, relax):
    from scipy.optimize import linprog
    al, be = tipping(N, D)
    C = V[TETS].mean(axis=2)
    E = len(EDGES); nmu, nw, ns = E, 24, 8; n = nmu + nw + ns
    A_ub = []; b_ub = []
    for d in range(8):
        for j in range(6):
            row = np.zeros(n); row[nmu + 3 * d:nmu + 3 * d + 3] = C[d, j]; row[nmu + nw + d] = -1.0
            A_ub.append(row); b_ub.append(0.0)
    A_eq = np.zeros((4, n)); b_eq = np.zeros(4)
    for k in range(3):
        for d in range(8):
            A_eq[k, nmu + 3 * d + k] = 1.0
        A_eq[k, :nmu] = -al[:, k]
    A_eq[3, :nmu] = 1.0; b_eq[3] = 1.0
    bounds = [(0, None)] * nmu + [(None, None)] * (nw + ns)
    cost = np.concatenate([be, np.zeros(nw), np.ones(ns)])
    r = linprog(cost, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if r.status != 0:
        return None
    phi = r.fun
    if phi >= 0 or relax is None:
        return phi, r.x[:nmu], r.x[nmu:nmu + nw].reshape(8, 3)
    n2 = n + nw
    A2 = [np.concatenate([row, np.zeros(nw)]) for row in A_ub]; b2 = list(b_ub)
    A2.append(np.concatenate([cost, np.zeros(nw)])); b2.append(relax * phi)
    for t in range(nw):
        r1 = np.zeros(n2); r1[nmu + t] = 1; r1[n + t] = -1; A2.append(r1); b2.append(0.0)
        r2 = np.zeros(n2); r2[nmu + t] = -1; r2[n + t] = -1; A2.append(r2); b2.append(0.0)
    r2 = linprog(np.concatenate([np.zeros(n), np.ones(nw)]), A_ub=np.array(A2), b_ub=b2, A_eq=np.hstack([A_eq, np.zeros((4, nw))]),
                 b_eq=b_eq, bounds=bounds + [(0, None)] * nw, method="highs")
    if r2.status != 0:
        return phi, r.x[:nmu], r.x[nmu:nmu + nw].reshape(8, 3)
    return phi, r2.x[:nmu], r2.x[nmu:nmu + nw].reshape(8, 3)


def check_boxes_b(lo, hi, mu, w):
    """Like check_boxes, but the box is in the 18 plane coefficients of {N_i . y <= 1}: lo, hi are K x 6 x 3."""
    K = lo.shape[0]
    zero = Iv(np.zeros(K))
    N = [[Iv(lo[:, i, t], hi[:, i, t]) for t in range(3)] for i in range(F)]
    V = []
    for (i, j, l) in TRIP:
        det = _dot(N[i], _cross(N[j], N[l]))
        a, b_, c_ = _cross(N[j], N[l]), _cross(N[l], N[i]), _cross(N[i], N[j])
        rd = det.recip()
        V.append([(a[t] + b_[t] + c_[t]) * rd for t in range(3)])
    excl = np.zeros(K, bool)
    for k in range(8):
        for l in NONINC[k]:
            excl |= ((_dot(N[l], V[k]) - 1.0).lo > 0)
    al, be = [], []
    for i, q in EDGES:
        ni2 = _dot(N[i], N[i]); nqi = _dot(N[q], N[i]); s = (ni2 * _dot(N[q], N[q]).sqrt()).recip()
        al.append([(ni2 * N[q][t] - nqi * N[i][t]) * s for t in range(3)])
        be.append((nqi - ni2) * s)
    phi_hi = np.zeros(K)
    acc = zero
    for e in range(len(EDGES)):
        acc = acc + be[e] * Iv(mu[:, e])
    phi_hi = acc.hi
    w7 = []
    for t in range(3):
        a_ = zero
        for e in range(len(EDGES)):
            a_ = a_ + al[e][t] * Iv(mu[:, e])
        for d in range(7):
            a_ = a_ - Iv(w[:, d, t])
        w7.append(a_)
    for d in range(8):
        wd = w7 if d == 7 else [Iv(w[:, d, t]) for t in range(3)]
        best = None
        for j in range(6):
            P4 = [V[v] for v in TETS[d, j]]
            cen = [(P4[0][t] + P4[1][t] + P4[2][t] + P4[3][t]) * 0.25 for t in range(3)]
            val = _dot(wd, cen).hi
            best = val if best is None else np.maximum(best, val)
        phi_hi = _up(phi_hi + best)
    status = np.where(excl, 2, np.where(phi_hi < 0, 1, 0))
    return status, phi_hi


def normalise_b(b):
    """same body with the origin at its true centroid, scaled so that the farthest vertex has distance 1."""
    N = np.asarray(b, float); D = np.ones(F)
    V = vertices(N, D); G = true_centroid(V)
    D = D - N @ G; V = V - G
    s = np.linalg.norm(V, axis=1).max()
    return N * s / D[:, None]
