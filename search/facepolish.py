"""CMA-ES on the face conditions only (one stable face, margins >= M0), from a given body, several step sizes.
usage: facepolish.py BODY.json OUTDIR [--m0 1e-4] [--runs 12] [--gens 4000]"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def free_face(b, m0):
    from slp import evaluate
    ev = evaluate(b)
    if not ev["ok"]:
        return 10.0, None
    a = ev["a"]; M = a @ a.T; nn = np.diag(M).copy(); R = M / nn[:, None]; np.fill_diagonal(R, -np.inf)
    s = R.max(1) - 1
    root = int(np.argmax(nn))
    s = np.delete(s, root)
    return float(np.maximum(m0 - s, 0).sum()), (ev, float(s.min()))


def run(args):
    b0, sigma, gens, seed, m0 = args
    import cma
    from slp import prune
    b = np.array(b0, float)
    best = (free_face(b, m0)[0], b.copy(), None)
    es = cma.CMAEvolutionStrategy(b.ravel(), sigma, {"popsize": 32, "verbose": -9, "seed": seed, "tolfun": 0, "tolx": 1e-14})
    for g in range(gens):
        X = es.ask(); J = []
        for x in X:
            bb = np.asarray(x).reshape(-1, 3); v, st = free_face(bb, m0); J.append(v)
            if v < best[0] and st is not None:
                best = (v, bb.copy(), st[1])
        es.tell(X, J)
        if best[0] == 0.0:
            break
    bb = prune(best[1])
    from slp import evaluate
    ev = evaluate(bb)
    return seed, sigma, best[0], len(bb), int(ev["S"]) if ev["ok"] else None, best[2], bb.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("body"); ap.add_argument("out")
    ap.add_argument("--m0", type=float, default=1e-4); ap.add_argument("--runs", type=int, default=12); ap.add_argument("--gens", type=int, default=4000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    b = json.load(open(a.body)); b = b["b"] if isinstance(b, dict) else b
    jobs = [(b, [1e-3, 3e-3, 1e-2, 3e-2][i % 4], a.gens, 6000 + i, a.m0) for i in range(a.runs)]
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(min(12, a.runs)) as pool:
        for seed, sg, v, F, S, mn, bb in pool.imap_unordered(run, jobs):
            print(time.strftime("%H:%M:%S"), "seed", seed, "sigma %.0e" % sg, "violation %.2e" % v, "F", F, "S", S, "min face margin", mn, flush=True)
            if v == 0.0:
                json.dump(bb, open(os.path.join(a.out, "monostable_F%d_seed%d.json" % (F, seed)), "w"))


if __name__ == "__main__":
    main()
