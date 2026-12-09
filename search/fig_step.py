"""Figure of the essay: the one step from 124 to 123 faces, drawn from the data of that step.
Panel 1: the 124-face body, the face that is taken away in black.
Panel 2: the body right after the deletion, faces and corners whose condition is violated in dark.
Panel 3: the repaired body, each face shaded by how far its plane was turned.
usage: fig_step.py OUT.svg"""
import json, math, os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slp import evaluate, prune

REMOVED = 7
b1 = np.array(json.load(open("upstream/planes124_polish.json")), float)
b2 = prune(np.delete(b1, REMOVED, axis=0))
b3 = np.array(json.load(open("runs/decim124/F123.json")), float)
e1, e2, e3 = evaluate(b1), evaluate(b2), evaluate(b3)
assert len(b2) == len(b3) == len(b1) - 1 and e1["S"] == 1 and e3["S"] == 1 and e3["U"] == 1

def unit(v):
    return v / np.linalg.norm(v)

n1 = e1["a"] / np.linalg.norm(e1["a"], axis=1, keepdims=True)
ez = -n1[e1["root"]]
apx = e1["Vc"][e1["apex"]]; apx = apx - (apx @ ez) * ez
ex = unit(apx); ey = np.cross(ez, ex)
el, az = math.radians(30), math.radians(-128)
cam = unit(math.cos(el) * (math.cos(az) * ex + math.sin(az) * ey) + math.sin(el) * ez)
up = unit(ez - (ez @ cam) * cam)
right = np.cross(up, cam)
light = unit(cam + 0.9 * up - 0.5 * right)

def polygons(ev):
    a, V, trip = ev["a"], ev["Vc"], ev["comb"]["trip"]
    n = a / np.linalg.norm(a, axis=1, keepdims=True)
    faces = [[] for _ in range(len(a))]
    for k, t in enumerate(trip):
        for i in t:
            faces[int(i)].append(k)
    polys = []
    for i, idx in enumerate(faces):
        c = V[idx].mean(axis=0)
        u = V[idx[0]] - c; u -= (u @ n[i]) * n[i]; u /= np.linalg.norm(u)
        w = np.cross(n[i], u)
        ang = [math.atan2((V[k] - c) @ w, (V[k] - c) @ u) for k in idx]
        polys.append([idx[j] for j in np.argsort(ang)])
    return n, V, polys

INK, GREY, DARK = "#1a1a1a", "#6b6b6b", "#8a8780"

def grey(t, lo=(0xcf, 0xcc, 0xc3)):
    lo = np.array(lo); hi = np.array([0xff, 0xff, 0xff])
    return "#%02x%02x%02x" % tuple(np.round(hi + (lo - hi) * t).astype(int))

P1 = np.column_stack([e1["Vc"] @ right, e1["Vc"] @ up])
BW, BH = 270.0, 190.0
sc = min(BW / np.ptp(P1[:, 0]), BH / np.ptp(P1[:, 1]))
cx0 = (P1[:, 0].max() + P1[:, 0].min()) / 2; cy0 = (P1[:, 1].max() + P1[:, 1].min()) / 2

def draw(ev, x0, y0, fill_of, dots=()):
    n, V, polys = polygons(ev)
    P = np.column_stack([V @ right, V @ up])
    X = lambda k: (x0 + BW / 2 + (P[k, 0] - cx0) * sc, y0 + BH / 2 - (P[k, 1] - cy0) * sc)
    frag = []
    for i in np.argsort(n @ cam):
        if n[i] @ cam <= 1e-9:
            continue
        f = fill_of(i)
        if f is None:
            f = grey(1.0 - (0.15 + 0.85 * max(0.0, float(n[i] @ light))))
        frag.append('<polygon points="%s" fill="%s"/>' % (" ".join("%.1f,%.1f" % X(k) for k in polys[i]), f))
    out = ['  <g stroke="%s" stroke-width="0.5" stroke-linejoin="round">' % INK + "".join(frag) + "</g>"]
    trip = ev["comb"]["trip"]
    for k in dots:
        if any(n[int(i)] @ cam > 1e-9 for i in trip[k]):
            p = X(k)
            out.append('  <circle cx="%.1f" cy="%.1f" r="3.2" fill="%s"/>' % (p[0], p[1], INK))
    return out

# data of the step
s2 = e2["s"]; t2 = e2["t"]
bad_faces = set(int(i) for i in e2["fi"] if s2[i] < 0)
bad_verts = [int(k) for k in e2["vk"] if t2[k] < 0]
n2 = e2["a"] / np.linalg.norm(e2["a"], axis=1, keepdims=True)
n3 = e3["a"] / np.linalg.norm(e3["a"], axis=1, keepdims=True)
rot = np.degrees(np.arccos(np.clip((n2 * n3).sum(axis=1), -1, 1)))
rmax = float(rot.max())
from decimate2 import face_areas
ar = face_areas(b1); share = 100 * ar[REMOVED] / ar.sum()

W, H = 960, 440
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" font-family="IBM Plex Mono, Menlo, monospace" font-size="12">' % (W, H),
       '  <title>The step from 124 to 123 faces in three drawings of the body: the face that is taken away, the %d further faces on which it would then rest and the %d further corners on which it could balance, and the repaired body shaded by how far each face was turned</title>' % (len(bad_faces), len(bad_verts)),
       '  <rect width="%d" height="%d" fill="#ffffff"/>' % (W, H)]
xs = [30, 345, 660]
svg += draw(e1, xs[0], 70, lambda i: INK if i == REMOVED else None)
svg += draw(e2, xs[1], 70, lambda i: DARK if i in bad_faces else None, dots=bad_verts)
svg += draw(e3, xs[2], 70, lambda i: grey(min(1.0, rot[i] / rmax) ** 0.5, lo=(0x55, 0x53, 0x4e)))

def text(x, y, rows, col=INK, weight=400):
    for i, r in enumerate(rows):
        svg.append('  <text x="%.1f" y="%.1f" fill="%s" font-weight="%d">%s</text>' % (x, y + 17 * i, col, weight, r))

text(xs[0], 40, ["1. Take one face away"], weight=600)
text(xs[1], 40, ["2. It is no longer the only one"], weight=600)
text(xs[2], 40, ["3. Repair"], weight=600)
text(xs[0], 300, ["The black face is removed. It has", "six corners and %.1f %% of the" % share, "surface. Its neighbours grow", "into the gap."], col=GREY)
text(xs[1], 300, ["The body has hardly changed. But now", "it would also stay lying on %d more" % len(bad_faces), "faces (dark), and it could balance", "on %d more corners (dots)." % len(bad_verts)], col=GREY)
text(xs[2], 300, ["Linear programs turn and shift all", "%d faces a little, until it rests" % len(b3), "on one face only and balances on one", "corner only. Darker: turned more,", "at most %.1f degrees." % rmax], col=GREY)
text(xs[0], 405, ["This was tried for each of the 124 faces. The repair worked for this one only."], col=INK)
svg.append("</svg>")
open(sys.argv[1], "w").write("\n".join(svg) + "\n")
print("bad faces", len(bad_faces), "bad verts", len(bad_verts), "rot max %.2f median %.3f" % (rmax, np.median(rot)), "share %.2f" % share, "n7.cam %.2f" % float(n1[REMOVED] @ cam))
