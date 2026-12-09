"""CMA-ES on the FREE margins (the exact criterion: every face except the resting one must have some face that blocks
it, every vertex except the apex some farther neighbour), for bodies that are mono-monostatic but degenerate.
usage: freepolish.py BODY.json OUT.json [--gens 3000] [--sigma 1e-6] [--seeds 8]"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
M0 = 1e-7


def free_margins(b):
    from slp import evaluate
    ev = evaluate(b)
    if not ev["ok"]:
        return None, None, ev
    a, V = ev["a"], ev["Vc"]
    M = a @ a.T; nn = np.diag(M).copy(); R = M / nn[:, None]; np.fill_diagonal(R, -np.inf); s = R.max(1) - 1
    W = V @ V.T; ww = np.diag(W).copy(); T = W / ww[:, None]; np.fill_diagonal(T, -np.inf)
    dup = np.abs(V[:, None, :] - V[None, :, :]).max(axis=2) < 1e-10 * np.sqrt(ww.max()); T[dup] = -np.inf
    t = T.max(1) - 1
    root, apex = int(np.argmax(nn)), int(np.argmax(ww))
    s = np.delete(s, root); t = t[[k for k in range(len(t)) if not dup[apex, k]]]
    return s, t, ev


def objective(b):
    s, t, ev = free_margins(b)
    if s is None:
        return 10.0, None
    return float(np.maximum(M0 - s, 0).sum() + np.maximum(M0 - t, 0).sum()), (s, t)


def run(args):
    b0, sigma, gens, seed = args
    import cma
    b = np.array(b0, float)
    best = (objective(b)[0], b.copy())
    es = cma.CMAEvolutionStrategy(b.ravel(), sigma, {"popsize": 48, "verbose": -9, "seed": seed, "CMA_diagonal": True, "tolfun": 0, "tolx": 1e-15})
    for g in range(gens):
        X = es.ask(); J = []
        for x in X:
            bb = np.asarray(x).reshape(-1, 3); v, st = objective(bb); J.append(v)
            if v < best[0] and st is not None:
                best = (v, bb.copy())
        es.tell(X, J)
        if best[0] == 0.0:
            break
    s, t, ev = free_margins(best[1])
    return seed, sigma, best[0], float(min(s.min(), t.min())), int((s < 0).sum()), int((t < 0).sum()), best[1].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("body"); ap.add_argument("out")
    ap.add_argument("--gens", type=int, default=3000); ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    b = json.load(open(a.body)); b = b["b"] if isinstance(b, dict) else b
    jobs = [(b, [1e-7, 1e-6, 1e-5, 3e-5][i % 4], a.gens, 5000 + i) for i in range(a.seeds)]
    import multiprocessing as mp
    mp.set_start_method("spawn")
    best = None
    with mp.Pool(a.workers) as pool:
        for seed, sg, v, mn, ns, nt, bb in pool.imap_unordered(run, jobs):
            print(time.strftime("%H:%M:%S"), "seed", seed, "sigma %.0e" % sg, "violation %.3e" % v, "min free margin %.3e" % mn, "neg faces", ns, "neg verts", nt, flush=True)
            if v == 0.0 and (best is None or mn > best[0]):
                best = (mn, bb)
    if best:
        json.dump(best[1], open(a.out, "w")); print("saved", a.out, "min margin %.3e" % best[0])


if __name__ == "__main__":
    main()
