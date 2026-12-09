"""Combinatorial types of simple hexahedra (6 faces, 8 vertices) and the number of tree-cotree cases.
A case = a spanning tree T of the vertex graph (edges along which vertices ascend), its cotree (edges across which
faces tip), a root vertex (the unstable one) and a root face (the stable one), up to the symmetries of the type.
usage: cases6.py"""
import itertools, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.spatial import ConvexHull

rng = np.random.default_rng(7)


def incidence(b):
    """faces -> sorted vertex lists of the simple polytope {x : b_i.x <= 1}, or None."""
    try:
        hull = ConvexHull(b)
    except Exception:
        return None
    if len(hull.vertices) < len(b) or (hull.equations[:, 3] >= -1e-9).any():
        return None
    trip = [tuple(sorted(int(x) for x in s)) for s in hull.simplices]
    if len(trip) != 2 * len(b) - 4:
        return None
    return trip


types = {}
for _ in range(4000):
    n = rng.normal(size=(6, 3)); n /= np.linalg.norm(n, axis=1, keepdims=True)
    b = n / rng.uniform(0.7, 1.4, size=(6, 1))
    trip = incidence(b)
    if trip is None:
        continue
    deg = tuple(sorted(sum(f in t for t in trip) for f in range(6)))
    types.setdefault(deg, trip)
print("face-degree sequences found:", sorted(types))

for deg, trip in sorted(types.items()):
    V = len(trip)
    edges = sorted({(i, j) for i, j in itertools.combinations(range(V), 2) if len(set(trip[i]) & set(trip[j])) == 2})
    # the two faces along each edge
    eface = {e: tuple(sorted(set(trip[e[0]]) & set(trip[e[1]]))) for e in edges}
    # automorphisms: vertex permutations that preserve the edge set (small: brute force over 8! is 40320)
    es = set(edges)
    autos = [p for p in itertools.permutations(range(V))
             if all(tuple(sorted((p[i], p[j]))) in es for i, j in edges)]
    # spanning trees: subsets of V-1 edges that connect everything
    trees = []
    for sub in itertools.combinations(edges, V - 1):
        comp = list(range(V))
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
            trees.append(frozenset(sub))
    # face permutation induced by a vertex automorphism
    def face_perm(p):
        m = {}
        for f in range(6):
            vs = frozenset(p[k] for k in range(V) if f in trip[k])
            g = [h for h in range(6) if frozenset(k for k in range(V) if h in trip[k]) == vs]
            m[f] = g[0]
        return m
    fperms = [face_perm(p) for p in autos]
    seen = set(); classes = 0
    for T in trees:
        for rv in range(V):
            for rf in range(6):
                key = (T, rv, rf)
                if key in seen:
                    continue
                classes += 1
                for p, fp in zip(autos, fperms):
                    seen.add((frozenset(tuple(sorted((p[i], p[j]))) for i, j in T), p[rv], fp[rf]))
    print("type", deg, "| vertices", V, "edges", len(edges), "| automorphisms", len(autos), "| spanning trees", len(trees),
          "| rooted tree-cotree cases", len(trees) * V * 6, "| up to symmetry", classes)
