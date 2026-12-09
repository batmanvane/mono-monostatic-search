"""Approach A, stage 2 with a beam: from a body with one face added (the added face is the last row), take away
two other faces. Round 1 keeps every repaired removal (never the added face), round 2 tries every face of each.
usage: stage2.py INSERTED.json OUTDIR [--workers N] [--beam B]"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from decimate2 import job, boost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--iters", type=int, default=90)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    def say(*x):
        print(time.strftime("%H:%M:%S"), *x, flush=True)
    from slp import evaluate
    b = np.array(json.load(open(a.start)), float)
    F = len(b)
    ev = evaluate(b)
    say("start F", F, "worst %.3e" % ev["worst"], "(added face = row %d)" % (F - 1))
    import multiprocessing as mp
    mp.set_start_method("spawn")
    pool = mp.Pool(a.workers)
    res = pool.map(job, [(b.tolist(), [k], a.iters, 1e-6) for k in range(F - 1)], chunksize=1)
    good = sorted([(w, k, bb) for k, w, bb in res if w is not None and w > 0], key=lambda g: -g[0])
    say("round 1: %d of %d removals repaired:" % (len(good), F - 1), " ".join("%s:%.1e" % (k, w) for w, k, _ in good))
    best = None
    for r, (w, k, bb) in enumerate(good[: a.beam]):
        json.dump(bb, open(os.path.join(a.out, "F%d_r%d.json" % (F - 1, r)), "w"))
        w2, bb2 = pool.apply(boost, ((bb, 120),))
        say("beam %d (removed %s): polished %.2e -> %.2e" % (r, k, w, w2))
        b1 = np.array(bb2)
        res2 = pool.map(job, [(b1.tolist(), [j], a.iters, 1e-6) for j in range(len(b1))], chunksize=1)
        good2 = sorted([(w3, j, b3) for j, w3, b3 in res2 if w3 is not None and w3 > 0], key=lambda g: -g[0])
        say("  round 2: %d of %d repaired" % (len(good2), len(b1)), " ".join("%s:%.1e" % (j, w3) for w3, j, _ in good2))
        for q, (w3, j, b3) in enumerate(good2[:3]):
            json.dump(b3, open(os.path.join(a.out, "F%d_r%d_%d.json" % (len(b3), r, q)), "w"))
            if best is None or w3 > best[0]:
                best = (w3, len(b3))
    say("finished; best body with two faces removed:", best)
    pool.close()


if __name__ == "__main__":
    main()
