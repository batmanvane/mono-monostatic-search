"""Certified upper bound for the fewest faces of a homogeneous mono-monostatic polyhedron.

The polyhedron is P = {x in R^3 : A_f x + B_f y + C_f z <= D_f, f = 1..F} with the integer rows of PLANES.
TRIPLES lists, for every vertex, the three planes that meet there (a certificate: it is CHECKED, not trusted).
Everything below is exact integer / rational arithmetic (Python int and fractions.Fraction); no float is used.

What is proved, in this order:
  1. every listed triple has independent normals; its intersection point v is a rational point that lies on
     exactly its three planes and strictly inside all the other half-spaces  (v is a simple vertex of P);
  2. for every listed vertex and each of the three plane pairs through it there is exactly one other listed
     vertex on the same pair, so each of its three edges ends at a listed vertex.  Since the graph of a
     polyhedron is connected, the list is the complete vertex set, P has no unbounded edge, hence P is a
     bounded convex polytope and P = conv(vertices);
  3. every plane carries a cycle of at least three vertices, so all F planes are facets, pairwise distinct;
  4. the centroid G of the uniform solid, from the exact tetrahedra (O, v_0, v_i, v_{i+1}) over a fan
     triangulation of every face (O = origin, which is strictly inside because all D_f > 0);
  5. faces: the foot of G on the plane of f is strictly inside f (stable) or strictly violates another
     half-space (not an equilibrium); never on the boundary.  Exactly one face is stable;
  6. vertices: v is unstable iff <v - G, w - v> < 0 for every other vertex w.  Every vertex but one has a
     neighbour w with <v - G, w - v> > 0 (so v - G is outside the closed normal cone: no equilibrium and not
     degenerate); the remaining vertex satisfies the strict inequality against all other vertices.
     Exactly one vertex is unstable;
  7. edges: the foot p of G on the line of the edge is never an end point; the edge is a saddle iff p is
     strictly between the end points and p - G = alpha n_f + beta n_g with alpha, beta > 0 (n_f, n_g the
     outward normals of its two faces).  No edge is a saddle.
Then the program prints the interval [6, F]: 6 is the lower bound quoted in the problem statement
(arXiv:2401.17906), F is the number of faces of the verified mono-monostatic polyhedron.
"""
import json
import sys
from fractions import Fraction
from itertools import combinations

PLANES = __PLANES__

TRIPLES = __TRIPLES__


def det3(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def main():
    F = len(PLANES)
    N = [tuple(p[:3]) for p in PLANES]
    D = [p[3] for p in PLANES]
    assert all(isinstance(x, int) for p in PLANES for x in p) and all(d > 0 for d in D)
    # distinct planes: no two rows are positive multiples of each other
    for f, g in combinations(range(F), 2):
        c = cross(N[f], N[g])
        assert c != (0, 0, 0) or dot(N[f], N[g]) < 0, "parallel planes with the same orientation"

    # 1. vertices as homogeneous integer points (X, Y, Z, W), W > 0:  v = (X, Y, Z) / W
    assert len(set(tuple(sorted(t)) for t in TRIPLES)) == len(TRIPLES)
    verts = []
    for (i, j, k) in TRIPLES:
        assert len({i, j, k}) == 3
        w = det3(N[i], N[j], N[k])
        assert w != 0, "dependent normals"
        cjk, cki, cij = cross(N[j], N[k]), cross(N[k], N[i]), cross(N[i], N[j])
        x = tuple(D[i] * cjk[t] + D[j] * cki[t] + D[k] * cij[t] for t in range(3))
        if w < 0:
            w, x = -w, tuple(-c for c in x)
        verts.append((x[0], x[1], x[2], w))
    for vi, (x, y, z, w) in enumerate(verts):
        on = set(TRIPLES[vi])
        for f in range(F):
            lhs = N[f][0] * x + N[f][1] * y + N[f][2] * z - D[f] * w
            if f in on:
                assert lhs == 0
            else:
                assert lhs < 0, "vertex outside a half-space or not simple"
    V = len(verts)

    # 2. every edge (plane pair) has exactly two listed vertices
    pair = {}
    for vi, t in enumerate(TRIPLES):
        for e in combinations(sorted(t), 2):
            pair.setdefault(e, []).append(vi)
    assert all(len(v) == 2 for v in pair.values()), "an edge does not end at a listed vertex"
    E = len(pair)
    assert V - E + F == 2
    # connectivity of the listed graph (not needed for the argument, a cheap sanity check)
    adj = [[] for _ in range(V)]
    for a, b in pair.values():
        adj[a].append(b)
        adj[b].append(a)
    seen, stack = {0}, [0]
    while stack:
        u = stack.pop()
        for q in adj[u]:
            if q not in seen:
                seen.add(q)
                stack.append(q)
    assert len(seen) == V

    # 3. face cycles
    on_face = [[] for _ in range(F)]
    for vi, t in enumerate(TRIPLES):
        for f in t:
            on_face[f].append(vi)
    cycles = []
    for f in range(F):
        vs = on_face[f]
        assert len(vs) >= 3, "plane is not a facet"
        nb = {v: [] for v in vs}
        for e, (a, b) in pair.items():
            if f in e:
                nb[a].append(b)
                nb[b].append(a)
        assert all(len(x) == 2 for x in nb.values())
        cyc = [vs[0], nb[vs[0]][0]]
        while True:
            a, b = nb[cyc[-1]]
            nxt = a if a != cyc[-2] else b
            if nxt == cyc[0]:
                break
            cyc.append(nxt)
        assert len(cyc) == len(vs), "face boundary is not a single cycle"
        cycles.append(cyc)

    # 4. exact centroid.  For the tetrahedron (O, p, q, r): 6 vol = |det|, centroid = (p + q + r) / 4.
    P3 = [(Fraction(x, w), Fraction(y, w), Fraction(z, w)) for (x, y, z, w) in verts]
    vol6 = Fraction(0)
    mom = [Fraction(0), Fraction(0), Fraction(0)]
    for f in range(F):
        cyc = cycles[f]
        p = P3[cyc[0]]
        sign = 0
        for a, b in zip(cyc[1:-1], cyc[2:]):
            q, r = P3[a], P3[b]
            d = det3(p, q, r)
            assert d != 0
            s = 1 if d > 0 else -1
            assert sign in (0, s), "face polygon is not convex in its cyclic order"
            sign = s
            d = abs(d)
            vol6 += d
            for t in range(3):
                mom[t] += d * (p[t] + q[t] + r[t])
    assert vol6 > 0
    G = tuple(m / (4 * vol6) for m in mom)
    # common denominator: G = (gx, gy, gz) / gw
    gw = 1
    for c in G:
        gw = gw * c.denominator // _gcd(gw, c.denominator)
    g = tuple(int(c * gw) for c in G)
    for f in range(F):
        assert dot(N[f], g) < D[f] * gw, "centroid not strictly inside"

    # 5. faces.  foot = G + lam n_f,  lam = (D_f - n_f.G) / |n_f|^2.  With the positive factor gw*|n_f|^2:
    #    n_j.foot - D_j  has the sign of  (n_j.g - D_j gw) |n_f|^2 + (D_f gw - n_f.g) (n_j.n_f)
    stable = []
    for f in range(F):
        nf2 = dot(N[f], N[f])
        slack_f = D[f] * gw - dot(N[f], g)
        vals = [(dot(N[j], g) - D[j] * gw) * nf2 + slack_f * dot(N[j], N[f]) for j in range(F) if j != f]
        worst = max(vals)
        assert worst != 0, "degenerate face"
        if worst < 0:
            stable.append(f)
    assert len(stable) == 1, "not exactly one stable face"

    # 6. vertices.  <v - G, w - v> with v = x/wv, w = y/ww, G = g/gw; positive factor wv^2 ww gw:
    #    (x gw - g wv) . (y wv - x ww)
    #    A vertex with one w giving a positive value is not an equilibrium (v - G is outside the closed normal
    #    cone, so it is not on its boundary either).  The neighbours are tried first as witnesses; a vertex
    #    without a positive neighbour is tested against ALL other vertices, as in the definition.
    unstable = []
    for a in range(V):
        xa = verts[a][:3]
        wa = verts[a][3]
        u = tuple(xa[t] * gw - g[t] * wa for t in range(3))
        ux = dot(u, xa)
        if any(dot(u, verts[b][:3]) * wa - ux * verts[b][3] > 0 for b in adj[a]):
            continue
        worst = max(dot(u, verts[b][:3]) * wa - ux * verts[b][3] for b in range(V) if b != a)
        assert worst != 0, "degenerate vertex"
        if worst < 0:
            unstable.append(a)
    assert len(unstable) == 1, "not exactly one unstable vertex"

    # 7. edges, in integers.  End points P = x_a / w_a, Q = x_b / w_b.  With E = x_b w_a - x_a w_b (a positive
    #    multiple of Q - P) and gp = g w_a - x_a gw (a positive multiple of G - P):
    #      tau = <G - P, Q - P> / |Q - P|^2 = tn / td,   tn = (gp.E) w_b,   td = gw (E.E) > 0,
    #      foot - G  is a positive multiple of  r = tn gw E - td w_b gp   (it is normal to the edge),
    #      r = alpha n_f + beta n_h  with  alpha ~ (r.n_f)|n_h|^2 - (r.n_h)(n_f.n_h),  beta ~ (r.n_h)|n_f|^2 - (r.n_f)(n_f.n_h)
    #    (both up to the positive Gram determinant).
    saddles = 0
    for (f, h), (a, b) in pair.items():
        xa, wa = verts[a][:3], verts[a][3]
        xb, wb = verts[b][:3], verts[b][3]
        Evec = tuple(xb[t] * wa - xa[t] * wb for t in range(3))
        gp = tuple(g[t] * wa - xa[t] * gw for t in range(3))
        tn = dot(gp, Evec) * wb
        td = gw * dot(Evec, Evec)
        assert td > 0 and tn != 0 and tn != td, "degenerate edge"
        if not (0 < tn < td):
            continue
        r = tuple(tn * gw * Evec[t] - td * wb * gp[t] for t in range(3))
        nf, nh = N[f], N[h]
        a11, a12, a22 = dot(nf, nf), dot(nf, nh), dot(nh, nh)
        assert a11 * a22 - a12 * a12 > 0
        b1, b2 = dot(r, nf), dot(r, nh)
        alpha = b1 * a22 - b2 * a12
        beta = a11 * b2 - a12 * b1
        if alpha > 0 and beta > 0:
            saddles += 1
    assert saddles == 0, "there is a saddle"

    print("faces %d, edges %d, vertices %d; stable face %d, unstable vertex %d, saddles %d"
          % (F, E, V, stable[0], unstable[0], saddles), file=sys.stderr)
    return F


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


if __name__ == "__main__":
    faces = main()
    print(json.dumps({"interval": ["6", str(faces)]}))
