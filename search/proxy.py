"""Step 1 of the global plan: does the tilt integral predict how many faces a body needs?
For a smooth body the face condition allows faces of angular size up to about 2 tan(beta) in normal space, and the
vertex condition allows vertices about 2 tan(beta) apart in radial space, beta = angle between the outward normal and
the radius from the centroid. Predicted counts are therefore proportional to
  M_face = integral over normal directions u of 1/tan^2(beta)   (excluding the normal cone of the unstable vertex)
  M_vert = integral over radial directions w of 1/tan^2(beta)   (excluding the radial shadow of the stable face)
For a polytope: for a normal u the boundary point is the support vertex; for a radial w it lies on the face it hits.
usage: proxy.py BODY.json [BODY.json ...]"""
import json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.spatial import ConvexHull
from slp import evaluate

def fib(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n; r = np.sqrt(1 - z * z); t = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([r * np.cos(t), r * np.sin(t), z])

def main():
    U = fib(200000)
    dOmega = 4 * np.pi / len(U)
    rows = []
    for path in sys.argv[1:]:
        b = np.array(json.load(open(path)), float)
        ev = evaluate(b)
        a, V = ev["a"], ev["Vc"]
        L = ConvexHull(V).volume ** (1 / 3); V = V / L; a = a * L
        h = 1 / np.linalg.norm(a, axis=1); n = a * h[:, None]
        F, root, apex = len(b), ev["root"], ev["apex"]
        Vu = np.unique(np.round(V, 12), axis=0)
        # faces: normal directions -> support vertex
        k = np.argmax(U @ Vu.T, axis=1)
        X = Vu[k]
        cosb = np.einsum("ij,ij->i", U, X) / np.linalg.norm(X, axis=1)
        apex_i = int(np.argmin(np.linalg.norm(Vu - V[apex], axis=1)))
        keep = k != apex_i
        tan2 = np.maximum(1 - cosb ** 2, 1e-300) / cosb ** 2
        Mf = float(np.sum(1 / tan2[keep]) * dOmega)
        # vertices: radial directions -> face hit (the one with the smallest h_i / (n_i . w))
        t = np.where(U @ n.T > 0, h[None, :] / np.maximum(U @ n.T, 1e-300), np.inf)
        j = np.argmin(t, axis=1)
        cosb2 = np.einsum("ij,ij->i", U, n[j])
        keep2 = j != root
        tan2b = np.maximum(1 - cosb2 ** 2, 1e-300) / cosb2 ** 2
        Mv = float(np.sum(1 / tan2b[keep2]) * dOmega)
        rows.append((path.split("/")[-1], F, len(Vu), h.max() / h.min(), Mf, Mv, F / Mf, len(Vu) / Mv,
                     float(np.mean(keep == False)), float(np.mean(keep2 == False))))
    print("%-26s %4s %4s %6s %9s %9s %8s %8s %6s %6s" % ("body", "F", "V", "hmax/hmin", "M_face", "M_vert", "F/Mf", "V/Mv", "apex%", "stab%"))
    for r in rows:
        print("%-26s %4d %4d %6.3f %9.2f %9.2f %8.3f %8.3f %6.3f %6.3f" % r)


if __name__ == "__main__":
    main()
