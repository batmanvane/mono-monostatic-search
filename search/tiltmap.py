"""Map of the tilt angle beta over normal directions, for the round 266-face and the long 116-face body.
Coordinates: polar angle from the normal of the resting face (0 = resting face, 180 = opposite), azimuth measured
from the direction of the balancing corner. usage: tiltmap.py OUT.png"""
import json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from slp import evaluate
from proxy import fib
U = fib(120000)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
for ax, (path, title) in zip(axes, [("runs/decim/F266.json", "round body, 266 faces"), ("upstream/planes116_polish.json", "long body, 116 faces (futurum-dev)")]):
    b = np.array(json.load(open(path)), float); ev = evaluate(b)
    a, V = ev["a"], ev["Vc"]; L = ConvexHull(V).volume ** (1 / 3); V = V / L; a = a * L
    n = a / np.linalg.norm(a, axis=1, keepdims=True)
    Vu = np.unique(np.round(V, 12), axis=0); apex_i = int(np.argmin(np.linalg.norm(Vu - V[ev["apex"]], axis=1)))
    k = np.argmax(U @ Vu.T, axis=1); X = Vu[k]
    beta = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", U, X) / np.linalg.norm(X, axis=1), -1, 1)))
    ez = n[ev["root"]]; ap = Vu[apex_i] - (Vu[apex_i] @ ez) * ez; ex = ap / np.linalg.norm(ap); ey = np.cross(ez, ex)
    pol = np.degrees(np.arccos(np.clip(U @ ez, -1, 1))); az = np.degrees(np.arctan2(U @ ey, U @ ex))
    m = k != apex_i
    sc = ax.scatter(az[m], pol[m], c=np.clip(beta[m], 0, 40), s=1.2, cmap="Greys_r", vmin=0, vmax=40, rasterized=True)
    ax.scatter(az[~m], pol[~m], c="#c9a227", s=1.2, rasterized=True)
    fn = np.array([np.degrees(np.arccos(np.clip(n[i] @ ez, -1, 1))) for i in range(len(n))]); fa = np.degrees(np.arctan2(n @ ey, n @ ex))
    ax.scatter(fa, fn, s=6, facecolors="none", edgecolors="#c0392b", linewidths=0.6)
    ax.set_title(title); ax.set_xlim(-180, 180); ax.set_ylim(180, 0)
    ax.set_xlabel("azimuth from the balancing corner (deg)"); ax.set_ylabel("angle from the resting face (deg)")
fig.colorbar(sc, ax=axes, label="tilt angle beta (deg): dark = small tilt = small faces needed")
fig.suptitle("Tilt between normal and radius over all normal directions. Gold: normals of the balancing corner. Red rings: face normals.")
plt.savefig(sys.argv[1], dpi=110)
