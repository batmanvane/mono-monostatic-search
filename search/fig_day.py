"""Figure of the essay: claims for the problem in the course of 7 December 2026 (CET), from the GitHub timelines.
usage: fig_day.py OUT.svg"""
import sys
INK, GREY, RULE = "#1a1a1a", "#6b6b6b", "#e3e0d8"
H0, H1 = 2.0, 23.0
x0, x1 = 90.0, 880.0
X = lambda h: x0 + (h - H0) / (H1 - H0) * (x1 - x0)
Y = lambda f: 350 - 0.37333 * f
def hm(s):
    h, m = s.split(":"); return int(h) + int(m) / 60
ocean = [("07:41", 344), ("08:31", 297), ("08:55", 281), ("12:09", 270), ("13:23", 192), ("14:18", 188)]
futur = [("10:43", 657), ("15:49", 124), ("22:42", 116)]
mine = [("13:40", 266), ("17:12", 123)]
s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 420" font-family="IBM Plex Mono, Menlo, monospace" font-size="12">',
     '  <title>Smallest number of faces claimed by each participant on Left to Solve in the course of 7 December 2026, as a step chart over the time of day</title>',
     '  <rect width="960" height="420" fill="#ffffff"/>',
     '  <text x="60" y="30" font-size="14" font-weight="600" fill="#1a1a1a">Faces of the smallest body claimed by each participant, 7 December 2026</text>',
     '  <text x="60" y="50" fill="#6b6b6b">off the scale: 56,946 (September), 23,294 and 8,368 (02:15), 4,805 (03:28), 4,607 (05:25)</text>']
s.append('  <g stroke="%s" stroke-width="1">' % RULE + "".join('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f"/>' % (x0, Y(v), x1, Y(v)) for v in (250, 500, 750)) + "</g>")
s.append('  <line x1="%d" y1="350" x2="%d" y2="350" stroke="%s" stroke-width="1"/>' % (x0, x1, INK))
s.append('  <g fill="%s" text-anchor="end">' % GREY + "".join('<text x="80" y="%.1f">%s</text>' % (Y(v) + 4, l) for v, l in ((0, "0"), (250, "250"), (500, "500"), (750, "750"))) + "</g>")
ticks = [(h, "%02d:00" % h) for h in (2, 6, 10, 14, 18, 22)]
s.append('  <g stroke="%s" stroke-width="1">' % INK + "".join('<line x1="%.1f" y1="350" x2="%.1f" y2="355"/>' % (X(h), X(h)) for h, _ in ticks) + "</g>")
s.append('  <g fill="%s" text-anchor="middle">' % GREY + "".join('<text x="%.1f" y="372">%s</text>' % (X(h), l) for h, l in ticks) + "</g>")
s.append('  <text x="%d" y="396" text-anchor="end" fill="%s">time of day (CET); proved lower bound: 6 faces</text>' % (x1, GREY))
def steps(pts, end=H1):
    d = "M%.1f,%.1f" % (X(hm(pts[0][0])), Y(pts[0][1]))
    for t, f in pts[1:]:
        d += " H%.1f V%.1f" % (X(hm(t)), Y(f))
    return d + " H%.1f" % X(end)
# single claims
for t, f, lab, anchor, dx, dy in (("02:40", 705, "705 magnusbjorklof", "start", 10, 4), ("07:59", 331, "Interne52105110 331", "end", -8, 20)):
    s.append('  <circle cx="%.1f" cy="%.1f" r="4" fill="#ffffff" stroke="%s" stroke-width="1.6"/>' % (X(hm(t)), Y(f), GREY))
    s.append('  <text x="%.1f" y="%.1f" fill="%s" text-anchor="%s">%s</text>' % (X(hm(t)) + dx, Y(f) + dy, GREY, anchor, lab))
s.append('  <path d="%s" fill="none" stroke="%s" stroke-width="2" stroke-dasharray="7 4"/>' % (steps(futur), GREY))
s.append('  <g fill="#ffffff" stroke="%s" stroke-width="1.6">' % GREY + "".join('<circle cx="%.1f" cy="%.1f" r="4"/>' % (X(hm(t)), Y(f)) for t, f in futur) + "</g>")
s.append('  <path d="%s" fill="none" stroke="%s" stroke-width="2"/>' % (steps(ocean), GREY))
s.append('  <g fill="%s">' % GREY + "".join('<circle cx="%.1f" cy="%.1f" r="4"/>' % (X(hm(t)), Y(f)) for t, f in ocean) + "</g>")
s.append('  <path d="%s" fill="none" stroke="%s" stroke-width="2.6"/>' % (steps(mine), INK))
s.append('  <g fill="%s">' % INK + "".join('<circle cx="%.1f" cy="%.1f" r="4.5"/>' % (X(hm(t)), Y(f)) for t, f in mine) + "</g>")
lab = [(X(hm("10:43")) + 10, Y(657) - 8, "futurum-dev 657", GREY, "start", 400),
       (X(hm("07:41")) - 6, Y(344) - 9, "Oceanswave 344", GREY, "end", 400),
       ((X(hm("08:55")) + X(hm("12:09"))) / 2, Y(281) - 8, "281", GREY, "middle", 400),
       (X(hm("13:23")) - 8, Y(192) + 16, "192, 13:23", GREY, "end", 400),
       (x1 + 6, Y(188) + 4, "188", GREY, "start", 400),
       (X(hm("15:49")) - 8, Y(124) + 18, "124, 15:49", GREY, "end", 400),
       (X(hm("13:40")) + 8, Y(266) - 22, "266, mine", INK, "start", 600),
       (X(hm("13:40")) + 8, Y(266) - 7, "13:40", INK, "start", 600),
       (X(hm("17:12")) + 14, Y(188) - 12, "123, mine, 17:12", INK, "start", 600),
       (X(hm("22:42")) - 6, Y(116) + 30, "116, 22:42", GREY, "end", 400)]
for x, y, t, c, a, w in lab:
    s.append('  <text x="%.1f" y="%.1f" fill="%s" text-anchor="%s" font-weight="%d">%s</text>' % (x, y, c, a, w, t))
s.append('  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1"/>' % (X(hm("17:12")) + 12, Y(188) - 16, X(hm("17:12")) + 4, Y(123) - 5, INK))
s.append("</svg>")
open(sys.argv[1], "w").write("\n".join(s) + "\n")
