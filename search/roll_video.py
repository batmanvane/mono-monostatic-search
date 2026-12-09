"""Animation for the essay: the 123-face body tipping from several starting positions to its resting face.
Quasi-static (no momentum): see rollsim.py.  usage: roll_video.py OUT.mp4 POSTER.png [CHECKDIR]"""
import math, subprocess, sys
import numpy as np
from scipy.spatial import ConvexHull
from PIL import Image, ImageDraw, ImageFont
from rollsim import Roller

R = Roller("runs/decim124/F123_boost1.json")
HMIN = float(R.h.min())
W, H, SS, FPS = 960, 540, 2, 30
STEP = math.radians(2.6)                      # rotation per frame
INK, GREY, GRID, SHADOW = (26, 26, 26), (107, 107, 107), (233, 231, 224), (222, 219, 211)
font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 15 * SS)
fontb = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 15 * SS, index=1)

def unit(v):
    return v / np.linalg.norm(v)

def rot(axis, ang):
    k = unit(axis); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K

def about(Rm, t, p, axis, ang):
    Q = rot(axis, ang)
    return Q @ Rm, p + Q @ (t - p)

def rest_pose(f):
    e3 = -R.n[f]
    c = R.V[R.polys[f]].mean(axis=0)
    e1 = R.V[R.apex] - c; e1 = unit(e1 - (e1 @ e3) * e3)
    e2 = np.cross(e3, e1)
    return np.array([e1, e2, e3]), np.array([0.0, 0.0, R.h[f]])

def corner_pose():
    e3 = -unit(R.V[R.apex])
    e1 = R.n[R.root]; e1 = unit(e1 - (e1 @ e3) * e3)
    e2 = np.cross(e3, e1)
    return np.array([e1, e2, e3]), np.array([0.0, 0.0, np.linalg.norm(R.V[R.apex])])

def segments_from_face(Rm, t, f):
    """yield (pivot, axis, angle, face_after) for the tips from face f to rest"""
    while True:
        tp = R.tip(f)
        if tp is None:
            return
        g, (k1, k2) = tp
        p = Rm @ R.V[k1] + t
        d = unit(Rm @ (R.V[k2] - R.V[k1]))
        th = math.acos(float(np.clip(R.n[f] @ R.n[g], -1, 1)))
        for sgn in (1, -1):
            R2, t2 = about(Rm, t, p, d, sgn * th)
            if (R2 @ R.n[g])[2] < -1 + 1e-9:
                break
        yield p, d, sgn * th, g
        Rm, t, f = R2, t2, g

# camera
el, az = math.radians(34), math.radians(-58)
cam = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
up = unit(np.array([0, 0, 1.0]) - cam[2] * cam); right = np.cross(up, cam)
light = unit(cam + 0.9 * up - 0.5 * right)
SCALE = 138.0 * SS

def shade(x):
    lo = np.array([0xc6, 0xc3, 0xba]); hi = np.array([255, 255, 255])
    return tuple(int(v) for v in np.round(lo + (hi - lo) * (0.12 + 0.88 * max(0.0, x))))

def render(Rm, t, focus, lines):
    img = Image.new("RGB", (W * SS, H * SS), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    def S(x):
        d = x - focus
        return (W * SS / 2 + SCALE * (d @ right), H * SS * 0.66 - SCALE * (d @ up))
    g0 = np.floor(focus[:2] / 0.5) * 0.5
    for i in range(-14, 15):
        a = g0[0] + 0.5 * i; b = g0[1] + 0.5 * i
        dr.line([S(np.array([a, g0[1] - 7, 0])), S(np.array([a, g0[1] + 7, 0]))], fill=GRID, width=SS)
        dr.line([S(np.array([g0[0] - 7, b, 0])), S(np.array([g0[0] + 7, b, 0]))], fill=GRID, width=SS)
    Vw = R.V @ Rm.T + t
    hull = ConvexHull(Vw[:, :2])
    dr.polygon([S(np.array([Vw[k, 0], Vw[k, 1], 0.0])) for k in hull.vertices], fill=SHADOW)
    nw = R.n @ Rm.T
    vis = nw @ cam
    for i in np.argsort(vis):
        if vis[i] <= 1e-9:
            continue
        dr.polygon([S(Vw[k]) for k in R.polys[i]], fill=shade(float(nw[i] @ light)), outline=(60, 60, 58), width=1)
    if any(vis[int(i)] > 1e-9 for i in R.trip[R.apex]):
        p = S(Vw[R.apex]); r = 4.5 * SS
        dr.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=INK)
    y = 22 * SS
    for j, (txt, bold) in enumerate(lines):
        dr.text((28 * SS, y), txt, fill=INK if bold else GREY, font=fontb if bold else font)
        y += 24 * SS
    return img.resize((W, H), Image.LANCZOS)

runs = []
corner = [int(i) for i in R.trip[R.apex]]
L = {f: len(R.path(f)) - 1 for f in range(R.F)}
c_short = min(corner, key=lambda f: L[f]); c_long = max(corner, key=lambda f: L[f])
far = max(range(R.F), key=lambda f: L[f]); high = int(np.argmax(R.h))
runs.append(("1  Balanced on its one corner, then a small push", ("corner", c_short)))
runs.append(("2  The same corner, pushed the other way", ("corner", c_long)))
runs.append(("3  Lying on its highest face", ("face", high)))
runs.append(("4  Lying on the face with the longest way", ("face", far)))

def frames():
    for title, (kind, f) in runs:
        if kind == "corner":
            Rm, t = corner_pose()
            segs = []
            pw = Rm @ R.V[R.apex] + t
            nwf = Rm @ R.n[f]
            ax = np.cross(nwf, np.array([0, 0, -1.0])); ang = math.acos(float(np.clip(-nwf[2], -1, 1)))
            segs.append((pw, ax, ang, f))
            R2, t2 = about(Rm, t, pw, ax, ang)
            segs += list(segments_from_face(R2, t2, f))
            total = len(segs) - 1
        else:
            Rm, t = rest_pose(f)
            segs = list(segments_from_face(Rm, t, f))
            total = len(segs)
        focus = np.array([t[0], t[1], 0.0])
        def hud(n):
            return [(title, True), ("tips: %d of %d" % (n, total), False),
                    ("height of the centre of mass: %.2f  (at rest: 1.00)" % (t[2] / HMIN), False)]
        for _ in range(24):
            yield render(Rm, t, focus, hud(0))
        done = 0
        for si, (p, d, A, g) in enumerate(segs):
            m = max(1, int(math.ceil(abs(A) / STEP)))
            R0, t0 = Rm, t
            for j in range(1, m + 1):
                Rm, t = about(R0, t0, p, d, A * j / m)
                focus = focus + 0.12 * (np.array([t[0], t[1], 0.0]) - focus)
                yield render(Rm, t, focus, hud(done))
            if not (kind == "corner" and si == 0):
                done += 1
        for _ in range(30):
            focus = focus + 0.12 * (np.array([t[0], t[1], 0.0]) - focus)
            yield render(Rm, t, focus, hud(done) + [("It stays.", True)])

out, poster = sys.argv[1], sys.argv[2]
check = sys.argv[3] if len(sys.argv) > 3 else None
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS),
                       "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "slow", "-movflags", "+faststart", out],
                      stdin=subprocess.PIPE)
n = 0
for img in frames():
    ff.stdin.write(img.tobytes())
    if n == 40:
        img.save(poster)
    if check and (n % 150 == 0 or n in (95, 610)):
        img.save("%s/f%04d.png" % (check, n))
    n += 1
ff.stdin.close(); ff.wait()
print("frames", n, "seconds %.1f" % (n / FPS), "runs", [(k, f, L[f]) for _, (k, f) in runs])
