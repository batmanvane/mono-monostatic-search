"""Hero figure for the essay: the 269-face body resting on its only stable face (orthographic line drawing).
usage: fig_body.py BODY.json OUT.svg"""
import json, os, sys, warnings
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
down = n[root]                                  # gravity: the stable face lies on the table
ez = -down
# view direction: horizontal, chosen so that the apex is seen well to one side
ap = V[apex] - (V[apex] @ ez) * ez
ex = ap / np.linalg.norm(ap)                    # apex direction projected on the table plane -> to the right
view = np.cross(ex, ez)                         # looking along -view; screen x = ex, screen y = ez
P2 = np.column_stack([V @ ex, V @ ez])
# edges = pairs of vertices sharing two planes
from itertools import combinations
pair = {}
for k, t in enumerate(trip):
    for e in combinations(sorted(int(x) for x in t), 2):
        pair.setdefault(e, []).append(k)
front = n @ view > 0
W, H, m = 960, 520, 60
sc = min((W - 2 * m - 300) / np.ptp(P2[:, 0]), (H - 2 * m - 40) / np.ptp(P2[:, 1]))
ox = 70 - P2[:, 0].min() * sc
oy = H - 70 + P2[:, 1].min() * sc
X = lambda p: (ox + p[0] * sc, oy - p[1] * sc)
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" font-family="IBM Plex Mono, Menlo, monospace" font-size="14">' % (W, H),
       '  <title>A convex body with 269 flat faces that has one stable and one unstable resting position</title>',
       '  <rect width="%d" height="%d" fill="#ffffff"/>' % (W, H)]
hid, vis = [], []
for (f, g), ks in pair.items():
    if len(ks) != 2:
        continue
    p, q = X(P2[ks[0]]), X(P2[ks[1]])
    seg = '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (p[0], p[1], q[0], q[1])
    (vis if (front[f] or front[g]) else hid).append(seg)
out.append('  <g stroke="#dcdad3" stroke-width="0.6">' + "".join(hid) + "</g>")
out.append('  <g stroke="#1a1a1a" stroke-width="0.8">' + "".join(vis) + "</g>")
ybase = oy - P2[:, 1].min() * sc
out.append('  <line x1="30" y1="%.1f" x2="%d" y2="%.1f" stroke="#1a1a1a" stroke-width="2"/>' % (ybase + 1.5, W - 330, ybase + 1.5))
g0 = X((0.0, 0.0))
out.append('  <circle cx="%.1f" cy="%.1f" r="4" fill="#ffffff" stroke="#1a1a1a" stroke-width="1.5"/>' % g0)
pa = X(P2[apex])
out.append('  <circle cx="%.1f" cy="%.1f" r="4.5" fill="#1a1a1a"/>' % pa)
tx = W - 300
rows = [("269 faces, 801 edges, 534 corners", "#1a1a1a", 600),
        ("", "", 0),
        ("It rests on exactly one face", "#1a1a1a", 400), ("(the one on the table).", "#1a1a1a", 400),
        ("", "", 0),
        ("It balances on exactly one", "#1a1a1a", 400), ("corner (black dot).", "#1a1a1a", 400),
        ("", "", 0),
        ("Open circle: centre of mass.", "#6b6b6b", 400),
        ("", "", 0),
        ("Checked in exact arithmetic.", "#6b6b6b", 400), ("Not yet understood by me.", "#6b6b6b", 400)]
y = 90
for text, col, wt in rows:
    if text:
        out.append('  <text x="%d" y="%d" fill="%s" font-weight="%d">%s</text>' % (tx, y, col, wt, text))
    y += 22
out.append("</svg>")
open(sys.argv[2], "w").write("\n".join(out) + "\n")
print("apex screen", pa, "centroid", g0, "extent", np.ptp(P2, axis=0), "n visible", len(vis), "hidden", len(hid))
