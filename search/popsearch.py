"""Weg 3 on the CPU: population search (separable CMA-ES) over all planes of a polyhedron, exact float64 evaluation
(Qhull, 0.4 ms per body). Many independent restarts run in parallel, each from the start body with one or more faces
removed, with different step sizes. The objective is the total violation of all margins below m0 (zero = mono-
monostatic with all margins >= m0); planes that become redundant simply disappear, which lowers the face count.
usage: popsearch.py BODY.json OUTDIR [--workers 20] [--restarts 60] [--gens 3000] [--pop 96] [--remove 1]"""
import argparse
import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

M0 = 1e-6


def violation(b):
    from slp import evaluate
    ev = evaluate(b)
    if not ev["ok"]:
        red = len(ev.get("redundant", [])) if "redundant" in ev else None
        return 10.0, None, red
    s = ev["s"][ev["fi"]]; t = ev["t"][ev["vk"]]
    v = float(np.maximum(M0 - s, 0).sum() + np.maximum(M0 - t, 0).sum())
    return v, ev, None


def run(args):
    b0, remove, sigma, gens, pop, seed, outdir, F0 = args
    import cma
    from slp import evaluate, prune
    rng = np.random.default_rng(seed)
    b = np.delete(np.array(b0, float), remove, axis=0)
    b = prune(b)
    ev = evaluate(b)
    b = ev["a"].copy()
    F = len(b)
    es = cma.CMAEvolutionStrategy(b.ravel(), sigma, {"popsize": pop, "verbose": -9, "seed": int(seed),
                                                      "CMA_diagonal": b.size > 240, "tolfun": 0, "tolx": 1e-12})
    best = (1e9, None)
    t0 = time.time()
    for g in range(gens):
        X = es.ask()
        J = []
        for x in X:
            bb = np.asarray(x).reshape(-1, 3)
            v, e, red = violation(bb)
            if e is None and red:                      # a plane fell out: evaluate the body without it
                bp = prune(bb)
                if bp is not None:
                    v, e, _ = violation(bp)
                    if e is not None:
                        v = v - 0.0                     # fewer faces is fine, no penalty
            J.append(v)
            if v < best[0]:
                best = (v, bb.copy() if e is None or len(bb) == F else bp.copy())
        es.tell(X, J)
        if best[0] == 0.0:
            break
    bb = prune(best[1]) if best[1] is not None else None
    ev = evaluate(bb) if bb is not None else None
    ok = ev is not None and ev["ok"] and ev["S"] == 1 and ev["U"] == 1 and ev["worst"] > 0
    res = dict(remove=[int(x) for x in np.atleast_1d(remove)], sigma=sigma, seed=int(seed), best_violation=best[0],
               F=None if bb is None else len(bb), S=None if ev is None else int(ev["S"]), U=None if ev is None else int(ev["U"]),
               worst=None if ev is None else float(ev["worst"]), gens=g + 1, seconds=time.time() - t0, ok=bool(ok))
    if ok and (len(bb) < F0 or len(remove) == 0):
        json.dump(bb.tolist(), open(os.path.join(outdir, "F%d_seed%d.json" % (len(bb), seed)), "w"))
    json.dump(dict(res, b=None if bb is None else bb.tolist()), open(os.path.join(outdir, "run_seed%d.json" % seed), "w"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--restarts", type=int, default=60)
    ap.add_argument("--gens", type=int, default=3000)
    ap.add_argument("--pop", type=int, default=96)
    ap.add_argument("--remove", type=int, default=1, help="how many faces to remove at the start of each restart")
    ap.add_argument("--sigmas", default="3e-4,1e-3,3e-3")
    ap.add_argument("--all-faces", action="store_true", help="one restart per face (remove exactly that face)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from slp import evaluate
    b = np.array(json.load(open(a.start)), float)
    ev = evaluate(b); b = ev["a"].copy()
    F0 = len(b)
    rng = np.random.default_rng(7)
    sig = [float(x) for x in a.sigmas.split(",")]
    jobs = []
    if a.all_faces:
        faces = [i for i in range(F0) if i != ev["root"]]
        for r, i in enumerate(faces):
            jobs.append((b.tolist(), np.array([i]), sig[r % len(sig)], a.gens, a.pop, 100 + r, a.out, F0))
    for r in range(0 if a.all_faces else a.restarts):
        rem = rng.choice([i for i in range(F0) if i != ev["root"]], size=a.remove, replace=False) if a.remove > 0 else np.array([], int)
        jobs.append((b.tolist(), rem, sig[r % len(sig)], a.gens, a.pop, 100 + r, a.out, F0))
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        for res in pool.imap_unordered(run, jobs):
            print(time.strftime("%H:%M:%S"), "remove %-12s sigma %.0e | best violation %.3e F %s S %s U %s worst %s | %d gens %.0fs%s" % (
                res["remove"], res["sigma"], res["best_violation"], res["F"], res["S"], res["U"],
                "%.2e" % res["worst"] if res["worst"] is not None else None, res["gens"], res["seconds"],
                "  <<< SUCCESS" if res["ok"] and res["F"] < F0 else ""), flush=True)


if __name__ == "__main__":
    main()


REG_EDGE = float(os.environ.get("REG_EDGE", "0"))      # minimal edge length relative to the mean edge length
REG_ANGLE = float(os.environ.get("REG_ANGLE", "0"))    # minimal angle (degrees) between neighbouring face normals
REG_W = float(os.environ.get("REG_W", "1e-3"))


def degeneracy(ev):
    """penalty for nearly degenerate geometry (collapsing edges, nearly coplanar neighbour faces); zero above the
    thresholds, so it does not change valid non-degenerate bodies"""
    if REG_EDGE <= 0 and REG_ANGLE <= 0:
        return 0.0
    trip, V, a = ev["comb"]["trip"], ev["Vc"], ev["a"]
    pairs = {}
    for k, t in enumerate(trip):
        s = sorted(int(x) for x in t)
        for e in ((s[0], s[1]), (s[0], s[2]), (s[1], s[2])):
            pairs.setdefault(e, []).append(k)
    edges = [(ks[0], ks[1], e) for e, ks in pairs.items() if len(ks) == 2]
    if not edges:
        return 0.0
    L = np.array([np.linalg.norm(V[x] - V[y]) for x, y, _ in edges])
    pen = 0.0
    if REG_EDGE > 0:
        pen += float(np.maximum(REG_EDGE - L / L.mean(), 0).sum())
    if REG_ANGLE > 0:
        n = a / np.linalg.norm(a, axis=1, keepdims=True)
        ang = np.degrees(np.arccos(np.clip([n[i] @ n[j] for _, _, (i, j) in edges], -1, 1)))
        pen += float(np.maximum(REG_ANGLE - ang, 0).sum() / 90.0)
    return REG_W * pen


def violation_reg(b):
    v, ev, red = violation(b)
    if ev is None:
        return v, ev, red
    return v + degeneracy(ev), ev, red
