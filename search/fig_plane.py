"""Figure of the essay: the same question in the plane. Three flat shapes on a line and, for each, the height of
the reference point above the line as the shape is rolled once around.
usage: fig_plane.py OUT.svg"""
import math, sys
INK, GREY, RULE = "#1a1a1a", "#6b6b6b", "#e3e0d8"
W, H = 960, 470
s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" font-family="IBM Plex Mono, Menlo, monospace" font-size="12">' % (W, H),
     '  <title>Three flat shapes and their energy when rolled once around: a disc, flat; a disc with a weight near the rim, one valley and one hill; an ellipse of uniform material, two valleys and two hills</title>',
     '  <rect width="%d" height="%d" fill="#ffffff"/>' % (W, H)]
def text(x, y, rows, col=INK, weight=400, anchor="start"):
    for i, r in enumerate(rows):
        s.append('  <text x="%.1f" y="%.1f" fill="%s" font-weight="%d" text-anchor="%s">%s</text>' % (x, y + 16 * i, col, weight, anchor, r))
cols = [60, 360, 660]
U = 62.0            # pixels per unit length
GROUND = 190
d, a, b = 0.45, 1.30, 1 / 1.30
shapes = [("A disc", lambda t: 1.0, ["No position is preferred.", "The landscape is flat."]),
          ("A disc with a weight", lambda t: 1.0 - d * math.cos(t), ["One valley, one hill. But the point", "from which one measures is the weight,", "not the middle: a roly-poly toy."]),
          ("An ellipse, one material", lambda t: math.sqrt(a * a * math.sin(t) ** 2 + b * b * math.cos(t) ** 2), ["Two valleys, two hills. For flat", "shapes of one material it is proved", "that there are never fewer."])]
for (x0, (title, hfun, note)) in zip(cols, shapes):
    cx = x0 + 120
    text(x0, 34, [title], weight=600)
    s.append('  <line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="2"/>' % (x0, GROUND + 1, x0 + 240, GROUND + 1, INK))
    if "ellipse" in title:
        s.append('  <ellipse cx="%.1f" cy="%.1f" rx="%.1f" ry="%.1f" fill="none" stroke="%s" stroke-width="1.6"/>' % (cx, GROUND - b * U, a * U, b * U, INK))
        gy = GROUND - b * U
    else:
        s.append('  <circle cx="%.1f" cy="%.1f" r="%.1f" fill="none" stroke="%s" stroke-width="1.6"/>' % (cx, GROUND - U, U, INK))
        gy = GROUND - U + (d * U if "weight" in title else 0.0)
    s.append('  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%d" stroke="%s" stroke-dasharray="4 3"/>' % (cx, gy, cx, GROUND, GREY))
    if "weight" in title:
        s.append('  <circle cx="%.1f" cy="%.1f" r="6" fill="%s"/>' % (cx, gy, INK))
    else:
        s.append('  <circle cx="%.1f" cy="%.1f" r="4" fill="#ffffff" stroke="%s" stroke-width="1.5"/>' % (cx, gy, INK))
    # energy curve
    px0, px1, py0, py1 = x0, x0 + 240, 250, 350
    Y = lambda v: py1 - (v - 0.4) / (1.6 - 0.4) * (py1 - py0)
    for v in (0.5, 1.0, 1.5):
        s.append('  <line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s"/>' % (px0, Y(v), px1, Y(v), RULE))
    pts = " ".join("%.1f,%.1f" % (px0 + (px1 - px0) * k / 180, Y(hfun(2 * math.pi * k / 180))) for k in range(181))
    s.append('  <polyline points="%s" fill="none" stroke="%s" stroke-width="2.2"/>' % (pts, INK))
    s.append('  <line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s"/>' % (px0, py1 + 8, px1, py1 + 8, INK))
    text(px0, py1 + 26, ["0°"], col=GREY); text(px1, py1 + 26, ["360°"], col=GREY, anchor="end")
    text(x0, 400, note, col=GREY)
text(60, 236, ["height of the marked point above the table while the shape is rolled once around"], col=GREY)
s.append("</svg>")
open(sys.argv[1], "w").write("\n".join(s) + "\n")
