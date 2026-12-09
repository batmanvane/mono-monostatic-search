"""Figure of the essay: the energy landscape of the 123-face body. Each face is a dot (tips still to go, height of
the centre of mass when the body lies on it), a line joins it to the face it tips onto.
usage: fig_land.py OUT.svg"""
import sys
import numpy as np
from rollsim import Roller

R = Roller("runs/decim124/F123_boost1.json")
paths = [R.path(f) for f in range(R.F)]
L = np.array([len(p) - 1 for p in paths])
H = R.h / R.h.min()
Hc = float(np.linalg.norm(R.V[R.apex]) / R.h.min())
INK, GREY, RULE, MID = "#1a1a1a", "#6b6b6b", "#e3e0d8", "#b9b6ae"
W, HH = 960, 470
x0, x1, y0, y1 = 90, 890, 70, 390
LM = int(L.max()) + 1
X = lambda l: x1 - l / LM * (x1 - x0)
Y = lambda v: y1 - (v - 1.0) / 2.3 * (y1 - y0)
s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" font-family="IBM Plex Mono, Menlo, monospace" font-size="12">' % (W, HH),
     '  <title>Energy landscape of the body with %d faces: every face is a dot at the height of the centre of mass when the body lies on it, plotted against the number of tips it still has to make; lines lead from each face to the next, and all of them end in the one resting face</title>' % R.F,
     '  <rect width="%d" height="%d" fill="#ffffff"/>' % (W, HH)]
for v in (1.0, 1.5, 2.0, 2.5, 3.0):
    s.append('  <line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s"/>' % (x0, Y(v), x1, Y(v), RULE))
    s.append('  <text x="%d" y="%.1f" fill="%s" text-anchor="end">%.1f</text>' % (x0 - 8, Y(v) + 4, GREY, v))
s.append('  <line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s"/>' % (x0, y1 + 12, x1, y1 + 12, INK))
for l in range(0, LM, 10):
    s.append('  <line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s"/>' % (X(l), y1 + 12, X(l), y1 + 17, INK))
    s.append('  <text x="%.1f" y="%d" fill="%s" text-anchor="middle">%d</text>' % (X(l), y1 + 32, GREY, l))
# all tipping steps, faint
seg = "".join('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (X(L[f]), Y(H[f]), X(L[p[1]]), Y(H[p[1]])) for f, p in enumerate(paths) if len(p) > 1)
s.append('  <g stroke="%s" stroke-width="1">' % MID + seg + "</g>")
def trace(p, width, extra=None):
    pts = ([extra] if extra else []) + [(X(L[f]), Y(H[f])) for f in p]
    return '  <polyline points="%s" fill="none" stroke="%s" stroke-width="%.1f" stroke-linejoin="round"/>' % (" ".join("%.1f,%.1f" % q for q in pts), INK, width)
far = int(L.argmax()); high = int(H.argmax())
corner = [int(i) for i in R.trip[R.apex]]
long_c = max(corner, key=lambda f: L[f])
s.append(trace(paths[far], 2.0))
s.append(trace(paths[high], 2.0))
cx = X(L[long_c] + 1); cy = Y(Hc)
for f in corner:
    s.append('  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.4" stroke-dasharray="5 3"/>' % (cx, cy, X(L[f]), Y(H[f]), INK))
s.append(trace(paths[long_c], 2.0))
s.append('  <g fill="%s">' % INK + "".join('<circle cx="%.1f" cy="%.1f" r="2.4"/>' % (X(L[f]), Y(H[f])) for f in range(R.F)) + "</g>")
s.append('  <circle cx="%.1f" cy="%.1f" r="5" fill="#ffffff" stroke="%s" stroke-width="1.8"/>' % (cx, cy, INK))
s.append('  <circle cx="%.1f" cy="%.1f" r="5.5" fill="%s"/>' % (X(0), Y(1.0), INK))
def text(x, y, rows, col=INK, weight=400, anchor="start"):
    for i, r in enumerate(rows):
        s.append('  <text x="%.1f" y="%.1f" fill="%s" font-weight="%d" text-anchor="%s">%s</text>' % (x, y + 16 * i, col, weight, anchor, r))
text(30, 34, ["Where the body goes from each of its faces"], weight=600)
text(cx - 12, cy - 6, ["balanced on the one corner:", "a push decides onto which of", "three faces it falls"], col=GREY, anchor="end")
text(X(L[far]) - 4, Y(H[far]) - 28, ["the longest way:", "%d tips" % L[far]], col=GREY)
text(X(3), Y(H[high]) - 40, ["the highest face:", "%d tips" % L[high]], col=GREY, anchor="end")
text(X(1.5), Y(1.07), ["the one face on which it stays"], col=INK, anchor="end", weight=600)
text(x1, y1 + 58, ["tips still to go"], col=GREY, anchor="end")
text(30, 56, ["height of the centre of mass above the table, resting = 1"], col=GREY)
s.append("</svg>")
open(sys.argv[1], "w").write("\n".join(s) + "\n")
print("far", far, L[far], H[far], "high", high, L[high], H[high], "corner", corner, L[corner], H[corner], Hc)
