"""Quasi-static tipping of the 123-face body: resting on a face, it tips over the edge beyond which the point
below the centre of mass lies (if there are several, the one it lies farthest beyond), onto the neighbouring
face, and so on until it rests. No momentum."""
import json, math, os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
from scipy.spatial import ConvexHull
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slp import evaluate


class Roller:
    def __init__(self, path):
        b = np.array(json.load(open(path)), float)
        ev = evaluate(b)
        assert ev["S"] == 1 and ev["U"] == 1
        L = ConvexHull(ev["Vc"]).volume ** (1 / 3)
        self.F = len(b)
        self.V = ev["Vc"] / L
        a = ev["a"] * L
        self.h = 1 / np.linalg.norm(a, axis=1)
        self.n = a * self.h[:, None]
        self.root, self.apex = ev["root"], ev["apex"]
        trip = ev["comb"]["trip"]
        self.trip = trip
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
        self.edge = {}
        for i, p in enumerate(self.polys):
            for j in range(len(p)):
                self.edge.setdefault(frozenset((p[j], p[(j + 1) % len(p)])), []).append(i)

    def tip(self, f):
        """-> (next face, (k1, k2) of the edge) or None if the body rests on f"""
        p = self.h[f] * self.n[f]
        best, arg = 0.0, None
        poly = self.polys[f]
        for j in range(len(poly)):
            k1, k2 = poly[j], poly[(j + 1) % len(poly)]
            m = np.cross(self.V[k2] - self.V[k1], self.n[f]); m /= np.linalg.norm(m)
            s = (p - self.V[k1]) @ m
            if s > best:
                best, arg = s, (k1, k2)
        if arg is None:
            return None
        g = [x for x in self.edge[frozenset(arg)] if x != f][0]
        return g, arg

    def path(self, f):
        out = [f]
        while True:
            t = self.tip(out[-1])
            if t is None:
                return out
            out.append(t[0])
            assert len(out) <= self.F + 1


if __name__ == "__main__":
    R = Roller(sys.argv[1] if len(sys.argv) > 1 else "runs/decim124/F123_boost1.json")
    L = np.array([len(R.path(f)) - 1 for f in range(R.F)])
    ok = all(R.path(f)[-1] == R.root for f in range(R.F))
    print("all paths end on the resting face:", ok, "| monotone energy:", all(all(R.h[p[i + 1]] < R.h[p[i]] for i in range(len(p) - 1)) for p in (R.path(f) for f in range(R.F))))
    print("tips: max %d (from face %d), median %d" % (L.max(), int(L.argmax()), int(np.median(L))))
    hr = R.h / R.h.min()
    print("highest face %d: height %.2f, tips %d" % (int(hr.argmax()), hr.max(), L[int(hr.argmax())]))
    ap = [int(i) for i in R.trip[R.apex]]
    print("faces at the balancing corner:", ap, "heights", np.round(hr[ap], 3), "tips", L[ap], "corner height %.2f" % (np.linalg.norm(R.V[R.apex]) / R.h.min()))
    print("resting face", R.root, "number of corners of resting face", len(R.polys[R.root]))
    # how many faces tip directly onto the resting face
    print("faces one tip away:", int((L == 1).sum()), "| distribution of tips:", np.bincount(np.minimum(L // 10, 8)))
