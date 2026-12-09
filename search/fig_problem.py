"""Figure 1 of the essay: what the problem asks. Three panels: a die, a body that tips, the 123-face body.
usage: fig_problem.py BODY.json OUT.svg"""
import json, os, sys, warnings
from itertools import combinations
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slp import evaluate

b = np.array(json.load(open(sys.argv[1])), float)
ev = evaluate(b)
assert ev["S"] == 1 and ev["U"] == 1
a, V, trip = ev["a"], ev["Vc"], ev["comb"]["trip"]
root, apex = ev["root"], ev["apex"]
n = a / np.linalg.norm(a, axis=1, keepdims=True)
ez = -n[root]                                   # up: the stable face lies on the table
ap = V[apex] - (V[apex] @ ez) * ez
ex = ap / np.linalg.norm(ap)                    # the balancing corner points to the right
view = np.cross(ex, ez)
P2 = np.column_stack([V @ ex, V @ ez])
pair = {}
for k, t in enumerate(trip):
    for e in combinations(sorted(int(x) for x in t), 2):
        pair.setdefault(e, []).append(k)
front = n @ view > 0

W, H, TABLE = 960, 400, 250
INK, GREY, LIGHT = "#1a1a1a", "#6b6b6b", "#dcdad3"
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" font-family="IBM Plex Mono, Menlo, monospace" font-size="12">' % (W, H),
       '  <title>Three sketches: a die that rests on any face, a slanted body that tips over because the point below its centre of mass lies outside the face it stands on, and the 123-face body lying on its only stable face</title>',
       '  <rect width="%d" height="%d" fill="#ffffff"/>' % (W, H)]

def table(x0, x1):
    out.append('  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="2"/>' % (x0, TABLE + 1, x1, TABLE + 1, INK))

def plumb(x, y):
    out.append('  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1" stroke-dasharray="4 3"/>' % (x, y, x, TABLE, GREY))
    out.append('  <circle cx="%.1f" cy="%.1f" r="4" fill="#ffffff" stroke="%s" stroke-width="1.5"/>' % (x, y, INK))

def text(x, y, rows, col=INK, weight=400, anchor="start"):
    for i, r in enumerate(rows):
        out.append('  <text x="%.1f" y="%.1f" fill="%s" font-weight="%d" text-anchor="%s">%s</text>' % (x, y + 17 * i, col, weight, anchor, r))

# panel 1: a die
x0, s = 70, 110
table(40, 250)
out.append('  <rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="%s" stroke-width="1.6"/>' % (x0, TABLE - s, s, s, INK))
plumb(x0 + s / 2, TABLE - s / 2)
text(40, 60, ["A die"], weight=600)
text(40, 290, ["The point below the centre", "of mass lies inside the face.", "It stays, on any of six faces."], col=GREY)

# panel 2: a slanted body that tips
bx, u = 330, 62.0
pts = [(0, 0), (1, 0), (2.5, 2), (1.5, 2)]
poly = " ".join("%.1f,%.1f" % (bx + u * x, TABLE - u * y) for x, y in pts)
table(300, 540)
out.append('  <polygon points="%s" fill="none" stroke="%s" stroke-width="1.6"/>' % (poly, INK))
gx, gy = bx + u * 1.25, TABLE - u * 1.0
plumb(gx, gy)
out.append('  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="4"/>' % (bx, TABLE - 1, bx + u, TABLE - 1, INK))
# tipping arrow around the right foot
cx, cy, r = bx + u, TABLE, 118.0
import math
a0, a1 = math.radians(40), math.radians(14)
p0 = (cx + r * math.cos(a0), cy - r * math.sin(a0)); p1 = (cx + r * math.cos(a1), cy - r * math.sin(a1))
out.append('  <path d="M%.1f,%.1f A%.1f,%.1f 0 0 1 %.1f,%.1f" fill="none" stroke="%s" stroke-width="1.6"/>' % (p0[0], p0[1], r, r, p1[0], p1[1], INK))
t = (math.sin(a1), math.cos(a1))                # direction of motion at the arrow head (clockwise)
nrm = (math.cos(a1), -math.sin(a1))
h = 9.0
out.append('  <polygon points="%.1f,%.1f %.1f,%.1f %.1f,%.1f" fill="%s"/>' % (
    p1[0] + t[0] * h, p1[1] + t[1] * h, p1[0] + nrm[0] * 4.5, p1[1] + nrm[1] * 4.5, p1[0] - nrm[0] * 4.5, p1[1] - nrm[1] * 4.5, INK))
text(300, 60, ["A slanted body"], weight=600)
text(300, 290, ["The point below the centre", "of mass lies outside the face", "(thick line). It tips over."], col=GREY)

# panel 3: the body
bx0, bx1 = 590, 925
sc = min((bx1 - bx0 - 20) / np.ptp(P2[:, 0]), 150 / np.ptp(P2[:, 1]))
ox = bx0 + 10 - P2[:, 0].min() * sc + ((bx1 - bx0 - 20) - np.ptp(P2[:, 0]) * sc) / 2
oy = TABLE + P2[:, 1].min() * sc
X = lambda p: (ox + p[0] * sc, oy - p[1] * sc)
hid, vis = [], []
for (f, g), ks in pair.items():
    if len(ks) != 2:
        continue
    p, q = X(P2[ks[0]]), X(P2[ks[1]])
    seg = '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (p[0], p[1], q[0], q[1])
    (vis if (front[f] or front[g]) else hid).append(seg)
table(570, 940)
out.append('  <g stroke="%s" stroke-width="0.6">' % LIGHT + "".join(hid) + "</g>")
out.append('  <g stroke="%s" stroke-width="0.8">' % INK + "".join(vis) + "</g>")
g0 = X((0.0, 0.0))
plumb(g0[0], g0[1])
pa = X(P2[apex])
out.append('  <circle cx="%.1f" cy="%.1f" r="4.5" fill="%s"/>' % (pa[0], pa[1], INK))
text(570, 60, ["The body with %d faces" % len(b)], weight=600)
text(570, 290, ["From every other face it tips", "on, face by face, until it lies", "on this one. On the black corner", "it could balance, nowhere else."], col=GREY)
text(40, 385, ["Open circle: centre of mass. Dashed line: straight down from it."], col=GREY)
out.append("</svg>")
open(sys.argv[2], "w").write("\n".join(out) + "\n")
print("extent", np.ptp(P2, axis=0), "scale %.1f" % sc, "apex", pa, "G", g0, "visible", len(vis), "hidden", len(hid))
