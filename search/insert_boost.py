"""Add one face and polish: which insertion frees the most margin?
usage: insert_boost.py BODY.json OUTDIR [--workers N] [--iters I] [--eps E] [--top T]
Candidates: truncate one vertex (new plane cutting it off at relative depth eps). Each candidate is polished by
max-min SLP; the best T bodies (F+1 faces) are written to OUTDIR/ins_rank##.json with their margins."""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def job(args):
    b, bnew, iters, tag = args
    from slp import slp, evaluate, prune
    try:
        b2 = prune(np.vstack([np.array(b, float), np.array(bnew, float)[None, :]]))
        if b2 is None or len(b2) != len(b) + 1:
            return tag, None, None
        ev = evaluate(b2)
        if not ev["ok"]:
            return tag, None, None
        bb, hist, ev2 = slp(b2, iters=iters, delta=2e-4, delta_max=1e-2, verbose=False)
        ok = ev2["worst"] > 0 and ev2["S"] == 1 and ev2["U"] == 1 and len(bb) == len(b) + 1
        return tag, (ev2["worst"] if ok else None), bb.tolist()
    except Exception:
        return tag, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--top", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from slp import evaluate
    b = np.array(json.load(open(a.start)), float)
    ev = evaluate(b)
    b = ev["a"].copy(); ev = evaluate(b)
    print(time.strftime("%H:%M:%S"), "start F", len(b), "worst %.3e" % ev["worst"], flush=True)
    V, trip = ev["comb"]["V"], ev["comb"]["trip"]
    G = V.mean(axis=0) * 0.0                       # b is centred: centroid at the origin
    cands = []
    for k in range(len(V)):
        v = V[k] - G
        bc = b[trip[k]].mean(axis=0)
        cands.append((b.tolist(), (bc + a.eps * v / (v @ v)).tolist(), a.iters, k))
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        res = pool.map(job, cands, chunksize=1)
    good = sorted([(w, tag, bb) for tag, w, bb in res if w is not None], key=lambda g: -g[0])
    print(time.strftime("%H:%M:%S"), "valid", len(good), "of", len(cands), "| best margins:",
          " ".join("%.2e(v%d)" % (w, tag) for w, tag, _ in good[:10]), flush=True)
    for r, (w, tag, bb) in enumerate(good[: a.top]):
        json.dump(bb, open(os.path.join(a.out, "ins_rank%02d.json" % r), "w"))


if __name__ == "__main__":
    main()
