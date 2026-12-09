"""Exact (rational) count of equilibria of a homogeneous convex polyhedron {x : b_i.x <= 1}.
usage: exact_counts.py RESULT.json MODE     (RESULT.json as written by small_search.py)
Independent of mmcore/slp: everything in fractions.Fraction, vertices from plane triples by Cramer's rule."""
import json, sys
from fractions import Fraction as Fr
from itertools import combinations

res = json.load(open(sys.argv[1]))[sys.argv[2]]
B = [[Fr(x).limit_denominator(10**9) for x in row] for row in res["body"]]
F = len(B)


def dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def sub(u, v):
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])


def cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def det3(r):
    return dot(r[0], cross(r[1], r[2]))


# vertices: triples of planes whose common point satisfies all other inequalities strictly
verts = {}
for tri in combinations(range(F), 3):
    M = [B[i] for i in tri]
    d = det3(M)
    if d == 0:
        continue
    one = (Fr(1), Fr(1), Fr(1))
    x = []
    for c in range(3):
        Mc = [list(r) for r in M]
        for r in range(3):
            Mc[r][c] = one[r]
        x.append(det3(Mc) / d)
    x = tuple(x)
    vals = [dot(B[j], x) - 1 for j in range(F) if j not in tri]
    if all(v < 0 for v in vals):
        verts[tri] = x
    elif all(v <= 0 for v in vals):
        raise SystemExit("degenerate vertex (more than three planes through a point)")
V = list(verts.items())
nV = len(V)
# faces: vertices on each plane, ordered around the face
faces = {}
for f in range(F):
    idx = [k for k, (tri, _) in enumerate(V) if f in tri]
    # order: neighbours share a second plane
    order = [idx[0]]
    while len(order) < len(idx):
        cur = order[-1]
        nxt = [k for k in idx if k not in order and len(set(V[k][0]) & set(V[cur][0])) == 2]
        order.append(nxt[0])
    faces[f] = order
edges = [(k, l) for k, l in combinations(range(nV), 2) if len(set(V[k][0]) & set(V[l][0])) == 2]
E = len(edges)
assert nV - E + F == 2, (nV, E, F)
# centroid: fan triangulation of every face, tetrahedra with the origin (which is interior since all rhs are 1 > 0)
vol = Fr(0); mom = [Fr(0)] * 3
for f, order in faces.items():
    p = V[order[0]][1]
    for i in range(1, len(order) - 1):
        q, r = V[order[i]][1], V[order[i + 1]][1]
        d = abs(det3([p, q, r]))
        vol += d
        for c in range(3):
            mom[c] += d * (p[c] + q[c] + r[c])
G = tuple(m / (4 * vol) for m in mom)
assert all(dot(B[j], G) < 1 for j in range(F))
# stable faces: the foot of G on the plane lies strictly inside all other half-spaces
S = 0; degenerate = 0; stable = []
for f in range(F):
    n = B[f]
    lam = (1 - dot(n, G)) / dot(n, n)
    foot = tuple(G[c] + lam * n[c] for c in range(3))
    m = max(dot(B[j], foot) - 1 for j in range(F) if j != f)
    if m == 0:
        degenerate += 1
    if m < 0:
        S += 1; stable.append(f)
# unstable vertices
U = 0; unstable = []
for k in range(nV):
    v = V[k][1]
    m = max(dot(sub(v, G), sub(V[l][1], v)) for l in range(nV) if l != k)
    if m == 0:
        degenerate += 1
    if m < 0:
        U += 1; unstable.append(k)
# saddles on edges
H = 0
for k, l in edges:
    p, q = V[k][1], V[l][1]
    d = sub(q, p)
    tau = dot(sub(G, p), d) / dot(d, d)
    if tau == 0 or tau == 1:
        degenerate += 1
    if not (0 < tau < 1):
        continue
    foot = tuple(p[c] + tau * d[c] for c in range(3))
    w = sub(foot, G)
    f, g = sorted(set(V[k][0]) & set(V[l][0]))
    nf, ng = B[f], B[g]
    # w = alpha nf + beta ng  (w is orthogonal to d, as are nf and ng)
    a11, a12, a22 = dot(nf, nf), dot(nf, ng), dot(ng, ng)
    b1, b2 = dot(w, nf), dot(w, ng)
    det = a11 * a22 - a12 * a12
    alpha = (b1 * a22 - b2 * a12) / det; beta = (a11 * b2 - a12 * b1) / det
    if alpha == 0 or beta == 0:
        degenerate += 1
    if alpha > 0 and beta > 0:
        H += 1
print("faces", F, "edges", E, "vertices", nV, "| exact (S, H, U) = (%d, %d, %d)" % (S, H, U), "| S - H + U =", S - H + U,
      "| degenerate tests:", degenerate, "| stable faces", stable, "unstable vertices", unstable)
