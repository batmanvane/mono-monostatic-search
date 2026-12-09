"""Check a smooth body found by the search on a finer mesh, and draw it.
usage (from mm/): python smooth/inspect_body.py RUN.json [OUT.png]"""
import json
import sys
import numpy as np
sys.path.insert(0, "smooth")
from shapes import Evaluator

d = json.load(open(sys.argv[1]))
c = np.array(d["c"])
for level in (5, 6):
    E = Evaluator(level=level, L=d["L"])
    r = E(c[None], full=True)
    beta = np.degrees(r["beta"][0])
    print("level %d (N %6d): proxy %8.1f min %d max %d sad %d conv %.2e ratio %.3f | tilt quantiles 5/25/50 %%: %.1f %.1f %.1f | min edge/mean %.3f" % (
        level, E.N, r["proxy"][0], r["nmin"][0], r["nmax"][0], r["nsad"][0], r["conv"][0], r["hratio"][0],
        *np.percentile(beta, [5, 25, 50]),
        float(np.min(np.linalg.norm(r["P"][0][E.T_np[:, 1]] - r["P"][0][E.T_np[:, 0]], axis=1)) / np.mean(np.linalg.norm(r["P"][0][E.T_np[:, 1]] - r["P"][0][E.T_np[:, 0]], axis=1)))))
if len(sys.argv) > 2:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    E = Evaluator(level=4, L=d["L"])
    r = E(c[None], full=True)
    P = r["P"][0] - r["G"][0]
    rho = r["rho"][0]
    fig = plt.figure(figsize=(12, 4.5))
    for k, (el, az) in enumerate(((20, -60), (20, 30), (-60, -60))):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        tri = P[E.T_np]
        val = rho[E.T_np].mean(axis=1)
        col = plt.cm.Greys((val - val.min()) / (np.ptp(val) + 1e-12) * 0.7 + 0.15)
        ax.add_collection3d(Poly3DCollection(tri, facecolors=col, edgecolors="none"))
        for m, mk in ((r["is_min"][0], "o"), (r["is_max"][0], "^")):
            idx = np.where(m)[0]
            ax.scatter(P[idx, 0], P[idx, 1], P[idx, 2], c="#c0392b", marker=mk, s=40)
        lim = np.abs(P).max()
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
        ax.view_init(el, az); ax.set_axis_off()
    fig.suptitle("%s: proxy %.0f, min %d, max %d, ratio %.2f (red: equilibria; grey: distance from centroid)" % (
        sys.argv[1].split("/")[-2], r["proxy"][0], r["nmin"][0], r["nmax"][0], r["hratio"][0]))
    plt.savefig(sys.argv[2], dpi=100)
