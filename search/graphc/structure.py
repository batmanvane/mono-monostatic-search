"""Structure check: adjacent witnesses, two rooted trees, tree-cotree choice.
usage: structure.py BODY.json"""
import json, os, sys, warnings
from itertools import combinations
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from slp import evaluate
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

b = np.array(json.load(open(sys.argv[1])), float)
ev = evaluate(b)
a, V, trip = ev["a"], ev["Vc"], ev["comb"]["trip"]
F, NV = len(a), len(V)
root, apex = ev["root"], ev["apex"]
# edges: pairs of planes shared by exactly two vertices
pair = {}
for k, t in enumerate(trip):
    for e in combinations(sorted(int(x) for x in t), 2):
        pair.setdefault(e, []).append(k)
edges = [(fg, tuple(ks)) for fg, ks in pair.items() if len(ks) == 2]
bad = [fg for fg, ks in pair.items() if len(ks) != 2]
E = len(edges)
print("F", F, "V", NV, "E", E, "Euler", NV - E + F, "| plane pairs with !=2 vertices:", len(bad), "| S", ev["S"], "U", ev["U"], "worst %.2e" % ev["worst"])
nn = (a * a).sum(1); ww = (V * V).sum(1)
# admissible adjacent witnesses
fw = {i: [] for i in range(F)}      # face i -> list of (edge index, witness face)
vw = {k: [] for k in range(NV)}     # vertex k -> list of (edge index, witness vertex)
for ei, ((f, g), (k, l)) in enumerate(edges):
    if a[g] @ a[f] > nn[f]: fw[f].append((ei, g))
    if a[f] @ a[g] > nn[g]: fw[g].append((ei, f))
    if V[l] @ V[k] > ww[k]: vw[k].append((ei, l))
    if V[k] @ V[l] > ww[l]: vw[l].append((ei, k))
nf = np.array([len(fw[i]) for i in range(F)]); nv = np.array([len(vw[k]) for k in range(NV)])
print("faces without adjacent witness:", [i for i in range(F) if nf[i] == 0], "(stable face is %d)" % root)
print("vertices without adjacent witness:", [k for k in range(NV) if nv[k] == 0], "(unstable vertex is %d)" % apex)
print("faces by number of admissible adjacent witnesses:", dict(zip(*np.unique(nf, return_counts=True))))
print("vertices by number of admissible adjacent witnesses:", dict(zip(*np.unique(nv, return_counts=True))))
# global (non-adjacent allowed) witnesses for comparison
M = a @ a.T / nn[:, None] - 1; np.fill_diagonal(M, -np.inf)
T = V @ V.T / ww[:, None] - 1; np.fill_diagonal(T, -np.inf)
adjF = {i: {g for _, g in fw[i]} for i in range(F)}
print("faces whose BEST witness (largest margin) is adjacent: %d of %d" % (sum(int(M[i].argmax()) in adjF[i] for i in range(F) if i != root), F - 1))
adjV = {k: {l for _, l in vw[k]} for k in range(NV)}
print("vertices whose BEST witness is adjacent: %d of %d" % (sum(int(T[k].argmax()) in adjV[k] for k in range(NV) if k != apex), NV - 1))

def depth(parent, r):
    d = {}
    def go(x):
        if x == r: return 0
        if x in d: return d[x]
        d[x] = 1 + go(parent[x]); return d[x]
    return max(go(x) for x in parent)
# steepest choice trees
pf = {i: max(fw[i], key=lambda w: a[w[1]] @ a[i])[1] for i in range(F) if i != root}
pv = {k: max(vw[k], key=lambda w: V[w[1]] @ V[k])[1] for k in range(NV) if k != apex}
import sys as _s; _s.setrecursionlimit(10000)
print("tree depths with the steepest adjacent witness: faces", depth(pf, root), "vertices", depth(pv, apex))
# edges that are admissible for a face AND for a vertex
both = sum(1 for ei, ((f, g), (k, l)) in enumerate(edges)
           if (any(e == ei for e, _ in fw[f]) or any(e == ei for e, _ in fw[g])) and (any(e == ei for e, _ in vw[k]) or any(e == ei for e, _ in vw[l])))
neither = sum(1 for ei, ((f, g), (k, l)) in enumerate(edges)
           if not (any(e == ei for e, _ in fw[f]) or any(e == ei for e, _ in fw[g]) or any(e == ei for e, _ in vw[k]) or any(e == ei for e, _ in vw[l])))
print("edges admissible for a face and for a vertex:", both, "| for neither:", neither, "of", E)
# steepest choice: overlap
usedF = {max(fw[i], key=lambda w: a[w[1]] @ a[i])[0] for i in range(F) if i != root}
usedV = {max(vw[k], key=lambda w: V[w[1]] @ V[k])[0] for k in range(NV) if k != apex}
print("steepest choice: face edges", len(usedF), "vertex edges", len(usedV), "overlap", len(usedF & usedV), "unused", E - len(usedF | usedV))
# tree-cotree: perfect matching of (faces != root) + (vertices != apex) into distinct edges
items = [("f", i) for i in range(F) if i != root] + [("v", k) for k in range(NV) if k != apex]
rows, cols = [], []
for r, (kind, x) in enumerate(items):
    for ei, _ in (fw[x] if kind == "f" else vw[x]):
        rows.append(r); cols.append(ei)
G = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(items), E))
m = maximum_bipartite_matching(G, perm_type="column")
print("items", len(items), "edges", E, "matched", int((m >= 0).sum()), "-> tree-cotree choice exists:", bool((m >= 0).all() and len(items) == E))
if (m >= 0).all():
    pf2 = {}; pv2 = {}
    for r, (kind, x) in enumerate(items):
        ei = int(m[r]); (f, g), (k, l) = edges[ei]
        if kind == "f": pf2[x] = g if f == x else f
        else: pv2[x] = l if k == x else k
    print("tree depths in the tree-cotree choice: faces", depth(pf2, root), "vertices", depth(pv2, apex))
    json.dump(dict(root=int(root), apex=int(apex), face_parent={int(k): int(v) for k, v in pf2.items()}, vertex_parent={int(k): int(v) for k, v in pv2.items()}), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "trees123.json"), "w"))
