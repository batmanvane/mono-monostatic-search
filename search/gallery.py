"""Gallery of the bodies met during the search, and an animation over the face count.
Every polyhedron is drawn the same way: resting face down, balancing corner to the right, flat shading, scaled to
the same volume. usage (from mm/): python gallery.py OUTDIR"""
import json, math, os, sys, glob, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
from scipy.spatial import ConvexHull
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slp import evaluate

INK, GREY = (26, 26, 26), (107, 107, 107)
FONT = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 26)
FONTB = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 28, index=1)


def unit(v):
    return v / np.linalg.norm(v)


def polyhedron(b):
    ev = evaluate(np.array(b, float))
    a, V, trip = ev["a"], ev["Vc"], ev["comb"]["trip"]
    L = ConvexHull(V).volume ** (1 / 3); V = V / L; a = a * L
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
        polys.append([idx[j] for j in np.argsort([math.atan2((V[k] - c) @ w, (V[k] - c) @ u) for k in idx])])
    ez = -n[ev["root"]]
    ap = V[ev["apex"]] - (V[ev["apex"]] @ ez) * ez
    ex = unit(ap) if np.linalg.norm(ap) > 1e-9 else unit(np.cross(ez, [1, 0, 0]))
    ey = np.cross(ez, ex)
    R = np.array([ex, ey, ez])
    return dict(V=V @ R.T, n=n @ R.T, polys=polys, apex=ev["apex"], S=ev["S"], U=ev["U"], F=len(a))


def mesh_body(P, T):
    """smooth body given as a triangle mesh (vertices P relative to the centroid, triangles T)"""
    L = ConvexHull(P).volume ** (1 / 3); V = P / L
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True)
    rho = np.linalg.norm(V, axis=1)
    ez = -unit(V[int(np.argmin(rho))]); ap = V[int(np.argmax(rho))]; ap = ap - (ap @ ez) * ez; ex = unit(ap); ey = np.cross(ez, ex)
    R = np.array([ex, ey, ez])
    return dict(V=V @ R.T, n=n @ R.T, polys=[list(t) for t in T], apex=int(np.argmax(rho)), smooth=True)


def render(body, W=640, H=460, el=28, az=-60, scale=None, title=None, sub=None, edges=True):
    SS = 2
    img = Image.new("RGB", (W * SS, H * SS), (255, 255, 255)); dr = ImageDraw.Draw(img)
    e, a = math.radians(el), math.radians(az)
    cam = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    up = unit(np.array([0, 0, 1.0]) - cam[2] * cam); right = np.cross(up, cam)
    light = unit(cam + 0.9 * up - 0.5 * right)
    V = body["V"]; P = np.column_stack([V @ right, V @ up])
    sc = scale or 0.8 * min(W / np.ptp(P[:, 0]), (H - 110) / np.ptp(P[:, 1]))
    sc *= SS
    cx, cy = W * SS / 2, (H * SS + 60 * SS) / 2
    mx, my = (P[:, 0].max() + P[:, 0].min()) / 2, (P[:, 1].max() + P[:, 1].min()) / 2
    X = lambda k: (cx + (P[k, 0] - mx) * sc, cy - (P[k, 1] - my) * sc)
    vis = body["n"] @ cam
    lo, hi = np.array([0xc6, 0xc3, 0xba]), np.array([255, 255, 255])
    for i in np.argsort(vis):
        if vis[i] <= 1e-9:
            continue
        col = tuple(int(x) for x in np.round(lo + (hi - lo) * (0.12 + 0.88 * max(0.0, float(body["n"][i] @ light)))))
        dr.polygon([X(k) for k in body["polys"][i]], fill=col, outline=(70, 70, 66) if edges and not body.get("smooth") else None,
                   width=1)
    pa = X(body["apex"]); r = 5 * SS
    dr.ellipse([pa[0] - r, pa[1] - r, pa[0] + r, pa[1] + r], fill=INK)
    if title:
        dr.text((24 * SS // 2, 18 * SS // 2), title, fill=INK, font=FONTB)
    if sub:
        dr.text((24 * SS // 2, 58 * SS // 2), sub, fill=GREY, font=FONT)
    return img.resize((W, H), Image.LANCZOS)


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    items = [
        ("runs/decim/F280.json", "Round, 280 faces", "start of our search (from Oceanswave's 281)"),
        ("runs/decim/F266.json", "Round, 266 faces", "our first submission, 7 Dec 13:40"),
        ("upstream/planes124_polish.json", "Long, 124 faces", "futurum-dev's body, 7 Dec 15:49"),
        ("runs/decim124/F123_boost1.json", "Long, 123 faces", "our pull request, 7 Dec 17:12"),
        ("upstream/planes116_polish.json", "Long, 116 faces", "futurum-dev, 7 Dec 22:42, best known"),
        (sorted(glob.glob("runs/night/tip_cont_pop116all_run_seed128_run_seed105/tip_seed902.json"))[0], "115 faces, almost", "one flat hill left: two extra corners"),
        ("runs/weg1/needle_mono_F40_seed11024.json", "Needle, 20 faces", "one stable face, unstable at both ends"),
        ("runs/weg1/body10.json", "10 faces, degenerate", "two faces exactly on the threshold"),
    ]
    tiles = []
    for path, title, sub in items:
        d = json.load(open(path)); b = d["b"] if isinstance(d, dict) else d
        body = polyhedron(b)
        tiles.append(render(body, title=title, sub=sub))
        print("rendered", title, "S", body["S"], "U", body["U"], "F", body["F"], flush=True)
    # smooth Goemboec-like body from the GPU search
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "smooth"))
    from shapes import Evaluator
    dsm = json.load(open("smooth/runs/o_f_long_116_L8_run0/run0.json"))
    E = Evaluator(level=5, L=dsm["L"]); r = E(np.array([dsm["c"]]), full=True)
    tiles.append(render(mesh_body(r["P"][0] - r["G"][0], E.T_np), title="Smooth, Gömböc-like", sub="found by the GPU search, near-spherical"))
    cols = 3; rows = math.ceil(len(tiles) / cols)
    W, H = tiles[0].size
    grid = Image.new("RGB", (cols * W, rows * H), (255, 255, 255))
    for i, t in enumerate(tiles):
        grid.paste(t, ((i % cols) * W, (i // cols) * H))
    grid.save(os.path.join(out, "gallery.png"))
    # animation over the face count: our removal run 280 -> 264, then the long family 124 -> 123 -> 116
    frames = []
    seq = [("runs/decim/F%d.json" % F, "%d faces" % F, "removal and repair (our search)") for F in range(280, 263, -1) if os.path.exists("runs/decim/F%d.json" % F)]
    seq += [("upstream/planes124_polish.json", "124 faces", "a different shape: long (futurum-dev)"),
            ("runs/decim124/F123_boost1.json", "123 faces", "one face less (our pull request)"),
            ("upstream/planes116_polish.json", "116 faces", "best known body (futurum-dev)")]
    for path, title, sub in seq:
        body = polyhedron(json.load(open(path)))
        img = render(body, W=720, H=520, title=title, sub=sub)
        frames += [img] * (2 if "removal" in sub else 8)
    frames[0].save(os.path.join(out, "faces.gif"), save_all=True, append_images=frames[1:], duration=350, loop=0, optimize=True)
    print("saved", os.path.join(out, "gallery.png"), os.path.join(out, "faces.gif"))


if __name__ == "__main__":
    main()
