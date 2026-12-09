"""Figure of the essay: the 123-face body in two shaded views (convex body: the faces turned to the viewer
do not overlap, so no hidden-surface computation is needed).
usage: fig_iso.py BODY.json OUT.svg"""
import json, math, os, sys, warnings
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
F = len(b)
n = a / np.linalg.norm(a, axis=1, keepdims=True)
ez = -n[root]
ap = V[apex] - (V[apex] @ ez) * ez
ex = ap / np.linalg.norm(ap)
ey = np.cross(ez, ex)

faces = [[] for _ in range(F)]
for k, t in enumerate(trip):
    for i in t:
        faces[int(i)].append(k)
polys = []
for i in range(F):
    idx = faces[i]
    c = V[idx].mean(axis=0)
    u = V[idx[0]] - c; u -= (u @ n[i]) * n[i]; u /= np.linalg.norm(u)
    w = np.cross(n[i], u)
    ang = [math.atan2((V[k] - c) @ w, (V[k] - c) @ u) for k in idx]
    polys.append([idx[j] for j in np.argsort(ang)])

INK, GREY = "#1a1a1a", "#6b6b6b"

def shade(t):
    """t in [0,1] -> grey between #cfccc3 (away from the light) and #ffffff"""
    lo, hi = np.array([0xcf, 0xcc, 0xc3]), np.array([0xff, 0xff, 0xff])
    c = np.round(lo + (hi - lo) * t).astype(int)
    return "#%02x%02x%02x" % tuple(c)

def view(cam, right, up, light, box, mark_root=False):
    """Return svg fragments for the faces turned to the camera, fitted into box = (x0, y0, x1, y1)."""
    P = np.column_stack([V @ right, V @ up])
    x0, y0, x1, y1 = box
    sc = min((x1 - x0) / np.ptp(P[:, 0]), (y1 - y0) / np.ptp(P[:, 1]))
    ox = (x0 + x1) / 2 - (P[:, 0].max() + P[:, 0].min()) / 2 * sc
    oy = (y0 + y1) / 2 + (P[:, 1].max() + P[:, 1].min()) / 2 * sc
    X = lambda k: (ox + P[k, 0] * sc, oy - P[k, 1] * sc)
    frag = []
    for i in np.argsort(n @ cam):
        if n[i] @ cam <= 1e-9:
            continue
        pts = " ".join("%.1f,%.1f" % X(k) for k in polys[i])
        fill = "#8a8780" if (mark_root and i == root) else shade(0.15 + 0.85 * max(0.0, float(n[i] @ light)))
        frag.append('<polygon points="%s" fill="%s"/>' % (pts, fill))
    out = ['  <g stroke="%s" stroke-width="0.6" stroke-linejoin="round">' % INK + "".join(frag) + "</g>"]
    pa = X(apex)
    out.append('  <circle cx="%.1f" cy="%.1f" r="4.5" fill="%s"/>' % (pa[0], pa[1], INK))
    return out, sc

def unit(v):
    return v / np.linalg.norm(v)

W, H = 960, 470
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" font-family="IBM Plex Mono, Menlo, monospace" font-size="12">' % (W, H),
       '  <title>The body with %d faces in two shaded views: from above at an angle, and from below with the face it rests on in dark grey</title>' % F,
       '  <rect width="%d" height="%d" fill="#ffffff"/>' % (W, H)]
# view 1: from above at an angle, the balancing corner to the right
el, az = math.radians(32), math.radians(-62)
cam = unit(math.cos(el) * (math.cos(az) * ex + math.sin(az) * ey) + math.sin(el) * ez)
up = unit(ez - (ez @ cam) * cam)
right = np.cross(up, cam)
light = unit(cam + 0.9 * up - 0.5 * right)
f1, s1 = view(cam, right, up, light, (40, 70, 500, 380))
svg += f1
# view 2: from below, looking at the face it rests on
cam2 = -ez
right2 = ex
up2 = np.cross(cam2, right2)
light2 = unit(cam2 + 0.6 * up2 - 0.4 * right2)
f2, s2 = view(cam2, right2, up2, light2, (560, 90, 925, 360), mark_root=True)
svg += f2

def text(x, y, rows, col=INK, weight=400):
    for i, r in enumerate(rows):
        svg.append('  <text x="%.1f" y="%.1f" fill="%s" font-weight="%d">%s</text>' % (x, y + 17 * i, col, weight, r))

text(40, 40, ["Seen from above, at an angle"], weight=600)
text(560, 40, ["Seen from below"], weight=600)
text(40, 415, ["%d faces, %d edges, %d corners. Most faces are narrow strips" % (F, 3 * F - 6, 2 * F - 4),
               "which run towards the black corner."], col=GREY)
text(560, 415, ["Dark: the one face on which it rests,", "about a fifth of the surface.", "Black dot: the one corner on which it", "could balance."], col=GREY)
svg.append("</svg>")
open(sys.argv[2], "w").write("\n".join(svg) + "\n")
print("scales", s1, s2)
