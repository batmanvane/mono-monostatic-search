"""Two figures for the essay: the first search (v1.0, 281 -> 266) and the second (v2.0, 124 -> 123).
usage: fig_v12.py START_V1.json LABEL_V1 OUT_V1.svg OUT_V2.svg"""
import json, math, os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
from scipy.spatial import ConvexHull
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slp import evaluate

INK, GREY, RULE = "#1a1a1a", "#6b6b6b", "#e3e0d8"

def unit(v):
    return v / np.linalg.norm(v)

def grey(t, lo=(0xcf, 0xcc, 0xc3)):
    lo = np.array(lo); hi = np.array([0xff, 0xff, 0xff])
    return "#%02x%02x%02x" % tuple(np.round(hi + (lo - hi) * t).astype(int))

class Body:
    def __init__(self, path):
        b = np.array(json.load(open(path)), float)
        ev = evaluate(b)
        assert ev["S"] == 1 and ev["U"] == 1
        self.F = len(b)
        L = ConvexHull(ev["Vc"]).volume ** (1 / 3)
        self.a = ev["a"] * L; self.V = ev["Vc"] / L            # unit volume
        self.n = self.a / np.linalg.norm(self.a, axis=1, keepdims=True)
        self.h = 1 / np.linalg.norm(self.a, axis=1)
        self.root, self.apex = ev["root"], ev["apex"]
        trip = ev["comb"]["trip"]
        faces = [[] for _ in range(self.F)]
        for k, t in enumerate(trip):
            for i in t:
                faces[int(i)].append(k)
        self.polys = []
        for i, idx in enumerate(faces):
            c = self.V[idx].mean(axis=0)
            u = self.V[idx[0]] - c; u -= (u @ self.n[i]) * self.n[i]; u /= np.linalg.norm(u)
            w = np.cross(self.n[i], u)
            ang = [math.atan2((self.V[k] - c) @ w, (self.V[k] - c) @ u) for k in idx]
            self.polys.append([idx[j] for j in np.argsort(ang)])
        self.ez = -self.n[self.root]
        ap = self.V[self.apex] - (self.V[self.apex] @ self.ez) * self.ez
        self.ex = unit(ap); self.ey = np.cross(self.ez, self.ex)
        self.ratio = self.h.max() / self.h.min()

    def draw(self, cx, cy, sc, el=32, az=-62):
        el, az = math.radians(el), math.radians(az)
        cam = unit(math.cos(el) * (math.cos(az) * self.ex + math.sin(az) * self.ey) + math.sin(el) * self.ez)
        up = unit(self.ez - (self.ez @ cam) * cam); right = np.cross(up, cam)
        light = unit(cam + 0.9 * up - 0.5 * right)
        P = np.column_stack([self.V @ right, self.V @ up])
        mx = (P[:, 0].max() + P[:, 0].min()) / 2; my = (P[:, 1].max() + P[:, 1].min()) / 2
        X = lambda k: (cx + (P[k, 0] - mx) * sc, cy - (P[k, 1] - my) * sc)
        frag = []
        for i in np.argsort(self.n @ cam):
            if self.n[i] @ cam <= 1e-9:
                continue
            f = grey(1.0 - (0.15 + 0.85 * max(0.0, float(self.n[i] @ light))))
            frag.append('<polygon points="%s" fill="%s"/>' % (" ".join("%.1f,%.1f" % X(k) for k in self.polys[i]), f))
        pa = X(self.apex)
        return ['  <g stroke="%s" stroke-width="0.5" stroke-linejoin="round">' % INK + "".join(frag) + "</g>",
                '  <circle cx="%.1f" cy="%.1f" r="4" fill="%s"/>' % (pa[0], pa[1], INK)]

    def scatter(self, x0, y0, w, hgt, ymax):
        """each face as a dot: angle of its normal from the resting face (0..180) against its distance from the centre of mass"""
        ang = np.degrees(np.arccos(np.clip(self.n @ self.n[self.root], -1, 1)))
        r = self.h / self.h.min()
        out = ['  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s"/>' % (x0, y0 + hgt, x0 + w, y0 + hgt, INK),
               '  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s"/>' % (x0, y0, x0, y0 + hgt, INK)]
        for v in (1.0, 1.5, 2.0):
            y = y0 + hgt - (v - 1.0) / (ymax - 1.0) * hgt
            out.append('  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s"/>' % (x0, y, x0 + w, y, RULE))
            out.append('  <text x="%.1f" y="%.1f" fill="%s" text-anchor="end">%.1f</text>' % (x0 - 6, y + 4, GREY, v))
        for v in (0, 90, 180):
            out.append('  <text x="%.1f" y="%.1f" fill="%s" text-anchor="middle">%d°</text>' % (x0 + v / 180 * w, y0 + hgt + 16, GREY, v))
        dots = "".join('<circle cx="%.1f" cy="%.1f" r="2.2"/>' % (x0 + a_ / 180 * w, y0 + hgt - (v - 1.0) / (ymax - 1.0) * hgt) for a_, v in zip(ang, r))
        out.append('  <g fill="%s" fill-opacity="0.75">' % INK + dots + "</g>")
        return out

def text(svg, x, y, rows, col=INK, weight=400, anchor="start"):
    for i, r in enumerate(rows):
        svg.append('  <text x="%.1f" y="%.1f" fill="%s" font-weight="%d" text-anchor="%s">%s</text>' % (x, y + 17 * i, col, weight, anchor, r))

def box(svg, x, y, w, h, rows, bold=False):
    svg.append('  <rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="3" fill="#ffffff" stroke="%s" stroke-width="1.2"/>' % (x, y, w, h, INK))
    text(svg, x + w / 2, y + h / 2 + 4 - 8.5 * (len(rows) - 1), rows, anchor="middle", weight=600 if bold else 400)

def arrow(svg, x1, y1, x2, y2):
    svg.append('  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.4"/>' % (x1, y1, x2, y2, INK))
    d = unit(np.array([x2 - x1, y2 - y1])); nrm = np.array([-d[1], d[0]])
    p = np.array([x2, y2]); q = p - 9 * d
    svg.append('  <polygon points="%.1f,%.1f %.1f,%.1f %.1f,%.1f" fill="%s"/>' % (p[0], p[1], q[0] + 4 * nrm[0], q[1] + 4 * nrm[1], q[0] - 4 * nrm[0], q[1] - 4 * nrm[1], INK))

start_path, start_label, out1, out2 = sys.argv[1:5]
B0, B266 = Body(start_path), Body("runs/decim/F266.json")
B124, B123 = Body("upstream/planes124_polish.json"), Body("runs/decim124/F123_boost1.json")
SC = 150.0

# ---------------------------------------------------------------- v1.0
W, H = 960, 560
s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" font-family="IBM Plex Mono, Menlo, monospace" font-size="12">' % (W, H),
     '  <title>The first search: a loop of taking one face away, repairing and keeping the best try leads from a round body with 281 faces to one with 266; a step chart shows twelve faces in eighteen minutes and then three faces in almost two hours</title>',
     '  <rect width="%d" height="%d" fill="#ffffff"/>' % (W, H)]
text(s, 30, 34, ["First search (v1.0): take a face away, repair, repeat"], weight=600)
s += B0.draw(165, 165, SC)
s += B266.draw(795, 165, SC)
text(s, 165, 290, [start_label, "nearly round"], col=GREY, anchor="middle")
text(s, 795, 290, ["266 faces", "still nearly round"], col=GREY, anchor="middle")
bx, bw = 350, 260
box(s, bx, 70, bw, 40, ["take one face away"])
box(s, bx, 140, bw, 56, ["repair: linear programs move", "all other faces a little"])
box(s, bx, 226, bw, 40, ["keep the best of 22 tries"])
arrow(s, bx + bw / 2, 110, bx + bw / 2, 139); arrow(s, bx + bw / 2, 196, bx + bw / 2, 225)
s.append('  <path d="M%.1f,%.1f H%.1f V%.1f H%.1f" fill="none" stroke="%s" stroke-width="1.4"/>' % (bx + bw, 246, bx + bw + 22, 90, bx + bw + 12, INK))
arrow(s, bx + bw + 14, 90, bx + bw + 1, 90)
arrow(s, 292, 165, 344, 165); arrow(s, bx + bw + 30, 165, 660, 165)
# step chart of the run
log = [("10:53:56", 281), ("10:55:01", 280), ("10:56:03", 279), ("10:58:06", 278), ("11:01:31", 277), ("11:03:30", 275),
       ("11:05:16", 273), ("11:07:00", 272), ("11:08:45", 271), ("11:10:36", 270), ("11:12:10", 269), ("11:54:07", 268),
       ("12:31:14", 267), ("13:04:51", 266)]
def hours(t):
    hh, mm, ss = (int(x) for x in t.split(":")); return hh + mm / 60 + ss / 3600
x0, x1, y0, y1 = 90, 900, 350, 500
tx = lambda t: x0 + (t - 10.75) / (13.25 - 10.75) * (x1 - x0)
fy = lambda f: y1 - (f - 264) / (282 - 264) * (y1 - y0)
for f in (266, 270, 275, 281):
    s.append('  <line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s"/>' % (x0, fy(f), x1, fy(f), RULE))
    s.append('  <text x="%d" y="%.1f" fill="%s" text-anchor="end">%d</text>' % (x0 - 8, fy(f) + 4, GREY, f))
s.append('  <line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s"/>' % (x0, y1, x1, y1, INK))
for t, lab in ((11, "11:00"), (11.5, "11:30"), (12, "12:00"), (12.5, "12:30"), (13, "13:00")):
    s.append('  <line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s"/>' % (tx(t), y1, tx(t), y1 + 5, INK))
    s.append('  <text x="%.1f" y="%d" fill="%s" text-anchor="middle">%s</text>' % (tx(t), y1 + 20, GREY, lab))
d = "M%.1f,%.1f" % (tx(hours(log[0][0])), fy(log[0][1]))
for t, f in log[1:]:
    d += " H%.1f V%.1f" % (tx(hours(t)), fy(f))
d += " H%.1f" % tx(13.2)
s.append('  <path d="%s" fill="none" stroke="%s" stroke-width="2.2"/>' % (d, INK))
s.append('  <g fill="%s">' % INK + "".join('<circle cx="%.1f" cy="%.1f" r="3.2"/>' % (tx(hours(t)), fy(f)) for t, f in log) + "</g>")
text(s, tx(11.33), fy(277), ["12 faces in 18 minutes,", "22 tries at a time"], col=GREY)
text(s, tx(12.0), fy(272.5), ["then 3 faces in almost 2 hours,", "every face tried in each round"], col=GREY)
text(s, 30, 335, ["faces"], col=GREY)
text(s, x1, 545, ["time of day, 7 December"], col=GREY, anchor="end")
s.append("</svg>")
open(out1, "w").write("\n".join(s) + "\n")

# ---------------------------------------------------------------- v2.0
W, H = 960, 600
s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" font-family="IBM Plex Mono, Menlo, monospace" font-size="12">' % (W, H),
     '  <title>The second search: the nearly round body with 266 faces and the long body with 124 faces side by side, each with a plot of how far its faces are from the centre of mass, and the three steps that led from 124 to 123 faces</title>',
     '  <rect width="%d" height="%d" fill="#ffffff"/>' % (W, H)]
text(s, 30, 34, ["Second search (v2.0): start from a long body"], weight=600)
c1, c2 = 170, 500
s += B266.draw(c1, 150, SC)
s += B124.draw(c2, 150, SC)
text(s, c1, 262, ["266 faces, where v1.0 stopped"], col=INK, anchor="middle")
text(s, c2, 262, ["124 faces, the body of futurum-dev"], col=INK, anchor="middle")
arrow(s, 300, 150, 368, 150)
text(s, 334, 108, ["not", "a step:", ""], col=GREY, anchor="middle")
text(s, 334, 176, ["another", "shape"], col=GREY, anchor="middle")
pw, ph = 230, 150
s += B266.scatter(c1 - pw / 2 + 10, 330, pw, ph, 2.05)
s += B124.scatter(c2 - pw / 2 + 10, 330, pw, ph, 2.05)
text(s, c1 + 10, 300, ["farthest face %.1f times as far" % B266.ratio, "as the nearest"], col=GREY, anchor="middle")
text(s, c2 + 10, 300, ["farthest face %.1f times as far" % B124.ratio, "as the nearest"], col=GREY, anchor="middle")
text(s, 30, 530, ["Each dot is a face. Across: how far its direction is turned away from the face on which the body rests.",
                  "Up: its distance from the centre of mass, the nearest face being 1. The body tips from far faces to nearer ones.",
                  "In the long body the dots fall more steeply towards the left, so fewer faces are enough."], col=GREY)
bx, bw = 690, 240
text(s, bx, 70, ["What my agent did with it"], weight=600)
box(s, bx, 90, bw, 56, ["1  polish: smallest margin", "about 80 times larger"])
box(s, bx, 176, bw, 56, ["2  take each of the 124 faces", "away in turn, repair as in v1.0"])
box(s, bx, 262, bw, 56, ["3  one repair works:", "123 faces"], bold=True)
arrow(s, bx + bw / 2, 146, bx + bw / 2, 175); arrow(s, bx + bw / 2, 232, bx + bw / 2, 261)
arrow(s, 632, 150, 684, 150)
text(s, bx, 350, ["The long shape itself was found by", "others, who stretched the body while", "they removed faces, merged", "neighbouring faces, and added faces", "for a while to get out of dead ends."], col=GREY)
s.append("</svg>")
open(out2, "w").write("\n".join(s) + "\n")
print("ratios", B0.ratio, B266.ratio, B124.ratio, B123.ratio, "F", B0.F, B266.F, B124.F)
