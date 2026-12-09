"""Cut the 123-face body open and lay it flat: every face stays attached to the face it tips onto (the edges of
the tipping tree are the hinges), all other edges are cut. Faces are shaded by the height of the centre of mass
when the body lies on them. usage: fig_net.py OUT.svg"""
import sys
import numpy as np
from rollsim import Roller

R = Roller("runs/decim124/F123_boost1.json")
nxt, hinge = {}, {}
for f in range(R.F):
    t = R.tip(f)
    if t is not None:
        nxt[f] = t[0]; hinge[f] = t[1]
kids = {}
for f, g in nxt.items():
    kids.setdefault(g, []).append(f)

def unit(v):
    return v / np.linalg.norm(v)

flat = {}
root = R.root
c = R.V[R.polys[root]].mean(axis=0)
e1 = unit(R.V[R.polys[root][0]] - c); e2 = np.cross(R.n[root], e1)
flat[root] = {k: np.array([(R.V[k] - c) @ e1, (R.V[k] - c) @ e2]) for k in R.polys[root]}
stack = [root]
while stack:
    g = stack.pop()
    for f in kids.get(g, []):
        k1, k2 = hinge[f]
        a2, b2 = flat[g][k1], flat[g][k2]
        a3, b3 = R.V[k1], R.V[k2]
        u3 = unit(b3 - a3); w3 = np.cross(R.n[f], u3)          # in-plane frame of the child face
        u2 = unit(b2 - a2); w2 = np.array([-u2[1], u2[0]])
        # the child must lie on the other side of the hinge than the parent
        gc = np.mean([flat[g][k] for k in R.polys[g]], axis=0)
        fc3 = R.V[R.polys[f]].mean(axis=0)
        side_parent = (gc - a2) @ w2
        side_child = (fc3 - a3) @ w3
        s = -1.0 if side_parent * side_child > 0 else 1.0
        flat[f] = {k: a2 + ((R.V[k] - a3) @ u3) * u2 + s * ((R.V[k] - a3) @ w3) * w2 for k in R.polys[f]}
        stack.append(f)
assert len(flat) == R.F
P = np.array([p for f in flat for p in flat[f].values()])
W, H, M = 960, 720, 40
sc = min((W - 2 * M) / np.ptp(P[:, 0]), (H - 2 * M - 60) / np.ptp(P[:, 1]))
ox = W / 2 - (P[:, 0].max() + P[:, 0].min()) / 2 * sc
oy = (H - 60) / 2 + (P[:, 1].max() + P[:, 1].min()) / 2 * sc
hr = R.h / R.h.min()
def grey(t):
    lo, hi = np.array([0x4a, 0x48, 0x44]), np.array([0xff, 0xff, 0xff])
    return "#%02x%02x%02x" % tuple(np.round(hi + (lo - hi) * t).astype(int))
s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" font-family="IBM Plex Mono, Menlo, monospace" font-size="12">' % (W, H),
     '  <title>The body with %d faces cut open and laid flat, every face hinged to the face it tips onto</title>' % R.F,
     '  <rect width="%d" height="%d" fill="#ffffff"/>' % (W, H)]
frag = []
for f in sorted(range(R.F), key=lambda f: -hr[f]):
    pts = " ".join("%.1f,%.1f" % (ox + flat[f][k][0] * sc, oy - flat[f][k][1] * sc) for k in R.polys[f])
    frag.append('<polygon points="%s" fill="%s"/>' % (pts, "#1a1a1a" if f == root else grey((hr[f] - 1.0) / (hr.max() - 1.0) * 0.85 + 0.05)))
s.append('  <g stroke="#1a1a1a" stroke-width="0.5" stroke-linejoin="round" fill-opacity="0.92">' + "".join(frag) + "</g>")
s.append('  <text x="40" y="%d" fill="#6b6b6b">Black: the face on which it rests. Every other face hangs on the face it tips onto.</text>' % (H - 34))
s.append('  <text x="40" y="%d" fill="#6b6b6b">Darker grey: the centre of mass is higher when the body lies on that face.</text>' % (H - 17))
s.append("</svg>")
open(sys.argv[1], "w").write("\n".join(s) + "\n")
def inside(pt, poly):
    x, y = pt; n = len(poly); c = False
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c
cent = {f: np.mean([flat[f][k] for k in R.polys[f]], axis=0) for f in flat}
polys2 = {f: [tuple(flat[f][k]) for k in R.polys[f]] for f in flat}
over = sum(1 for f in flat for g in flat if f != g and inside(cent[f], polys2[g]))
print("faces whose centre lies inside another flat face:", over, "| extent", np.ptp(P, axis=0), "| children of the resting face:", len(kids.get(root, [])))

def cross(o, a, b):
    return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
def seg_x(p, q, r, t):
    d1, d2, d3, d4 = cross(r, t, p), cross(r, t, q), cross(p, q, r), cross(p, q, t)
    eps = 1e-9
    return (d1 > eps and d2 < -eps or d1 < -eps and d2 > eps) and (d3 > eps and d4 < -eps or d3 < -eps and d4 > eps)
pairs = []
fs = list(flat)
for i in range(len(fs)):
    for j in range(i + 1, len(fs)):
        A, B = polys2[fs[i]], polys2[fs[j]]
        if any(seg_x(A[x], A[(x+1) % len(A)], B[y], B[(y+1) % len(B)]) for x in range(len(A)) for y in range(len(B))):
            pairs.append((fs[i], fs[j]))
print("pairs of flat faces whose outlines cross:", len(pairs), pairs[:12])
