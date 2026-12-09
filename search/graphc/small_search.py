"""Global numerical search for a mono-monostatic polyhedron with few faces (generic planes: simple polytopes).
usage: small_search.py F SECONDS_PER_MODE OUT.json [ASPECT_MAX]
Modes: 'both' maximises min(mF, mV); 'faces' maximises mF (how far from one stable face);
'verts' maximises mV (how far from one unstable vertex).  mF = smallest margin of the faces other than the
nearest one, mV = smallest margin of the vertices other than the farthest one; a solution needs both > 0."""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import differential_evolution, minimize
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mmcore import analyse, counts

F = int(sys.argv[1]); BUDGET = float(sys.argv[2]); OUT = sys.argv[3]
AMAX = float(sys.argv[4]) if len(sys.argv) > 4 else 30.0
rng = np.random.default_rng(1000 + F)


def measures(b):
    """Acyclic margins: a face may only be blocked by a nearer face, a vertex only shadowed by a farther one
    (positive margins are unchanged by this; duplicate planes or coincident vertices cannot fake a solution)."""
    r = analyse(b)
    if not r["ok"]:
        return None
    a, V, dup = r["a"], r["V"], r["dup"]
    nn = (a * a).sum(1)
    R = a @ a.T / nn[:, None] - 1.0
    root = int(np.argmax(nn))
    okF = nn[None, :] > nn[:, None]
    okF[:, root] = True                     # a face that ties with the nearest one is not exempt
    okF[root, :] = False; np.fill_diagonal(okF, False)
    R[~okF] = -np.inf
    s = R.max(axis=1)                       # -inf only for the one nearest face
    ww = (V * V).sum(1)
    T = V @ V.T / ww[:, None] - 1.0
    apex = int(np.argmax(ww))
    okV = ww[None, :] > ww[:, None]
    okV[:, apex] = True                     # a vertex that ties with the farthest one is not exempt
    okV[dup[apex], :] = False
    T[~okV | dup] = -np.inf
    t = T.max(axis=1)                       # -inf only for the farthest vertex (and its copies)
    sf = s[np.isfinite(s)]; tf = t[np.isfinite(t)]
    if len(sf) == 0 or len(tf) == 0:
        return None
    h = 1.0 / np.sqrt(nn); Rr = np.sqrt(ww)
    D = np.linalg.norm(V[:, None] - V[None], axis=2); D[dup] = np.inf
    uniq = len(np.unique(np.round(V / Rr.max(), 9), axis=0))
    return dict(mF=float(sf.min()), mV=float(tf.min()), aspect=float(Rr.max() / h.min()), S=1 + int((sf < 0).sum()),
                U=1 + len(np.unique(np.round(V[np.isfinite(t) & (t < 0)] / Rr.max(), 9), axis=0)), nv=int(uniq),
                dmin=float(D.min() / Rr.max()), s=np.sort(sf).tolist(), t=np.sort(tf).tolist())


C = 0.05


def soft(margins):
    """Soft count of violated conditions: 0 when the margin is >= 1e-3, 1 when it is <= -C."""
    return float(np.clip((1e-3 - np.asarray(margins)) / C, 0.0, 1.0).sum())


def make(mode):
    def f(x):
        m = measures(x.reshape(F, 3))
        if m is None:
            return 100.0
        if mode.startswith("l1"):       # unclipped deficit: sum of the amounts by which conditions fail
            ds = float(np.clip(1e-3 - np.asarray(m["s"]), 0, None).sum()); dt = float(np.clip(1e-3 - np.asarray(m["t"]), 0, None).sum())
            val = {"l1both": ds + dt, "l1faces": ds, "l1verts": dt}[mode]
        else:
            val = {"both": soft(m["s"]) + soft(m["t"]), "faces": soft(m["s"]), "verts": soft(m["t"])}[mode]
        return val + 0.05 * max(0.0, m["aspect"] - AMAX)
    return f


def random_body():
    while True:
        n = rng.normal(size=(F, 3)); n /= np.linalg.norm(n, axis=1, keepdims=True)
        b = n / rng.uniform(0.6, 1.6, size=(F, 1))
        if measures(b) is not None:
            return b.ravel()


res = {}
MODES = sys.argv[5].split(",") if len(sys.argv) > 5 else ["both", "faces", "verts"]
for mode in MODES:
    f = make(mode); t0 = time.time(); best = (np.inf, None); runs = 0
    while time.time() - t0 < BUDGET:
        pop = np.array([random_body() for _ in range(10 * F)])
        de = differential_evolution(f, [(-3, 3)] * (3 * F), init=np.clip(pop, -3, 3), maxiter=220, tol=0, atol=0,
                                    mutation=(0.4, 1.0), recombination=0.8, polish=False, seed=int(rng.integers(1 << 30)))
        nm = minimize(f, de.x, method="Nelder-Mead", options=dict(maxfev=30000, xatol=1e-11, fatol=1e-13, adaptive=True))
        x = nm.x if nm.fun < de.fun else de.x
        runs += 1
        if f(x) < best[0]:
            best = (float(f(x)), x.copy())
    m = measures(best[1].reshape(F, 3))
    res[mode] = dict(value=best[0], runs=runs, seconds=round(time.time() - t0), body=best[1].reshape(F, 3).tolist(), **{k: v for k, v in m.items()})
    print(time.strftime("%H:%M:%S"), "F", F, mode, "objective %.4f" % best[0], "runs", runs,
          "| mF %.3e mV %.3e S %d U %d vertices %d aspect %.1f dmin %.1e" % (m["mF"], m["mV"], m["S"], m["U"], m["nv"], m["aspect"], m["dmin"]), flush=True)
    json.dump(res, open(OUT, "w"))
