"""Overshoot and prune (the step futurum-dev describes for 116): add K planes at once, polish the whole body,
then remove K+1 planes with a beam search (every face is a candidate in every round).
usage: overshoot.py BODY.json OUTDIR --verts v1,v2,... [--eps E] [--workers N] [--beam B] [--target F]"""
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
    ap.add_argument("--verts", required=True)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--iters", type=int, default=90)
    ap.add_argument("--target", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    say = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    from slp import evaluate, slp, prune
    b = np.array(json.load(open(a.start)), float)
    ev = evaluate(b); b = ev["a"].copy(); ev = evaluate(b)
    F0 = len(b); target = a.target or F0 - 1
    V, trip = ev["comb"]["V"], ev["comb"]["trip"]
    new = []
    for k in (int(x) for x in a.verts.split(",")):
        v = V[k]; bc = b[trip[k]].mean(axis=0)
        new.append(bc + a.eps * v / (v @ v))
    b1 = prune(np.vstack([b, np.array(new)]))
    e1 = evaluate(b1)
    say("start F", F0, "worst %.3e; with %d added planes: F %d, S %d U %d worst %.3e" % (ev["worst"], len(new), len(b1), e1["S"], e1["U"], e1["worst"]))
    b1, hist, e1 = slp(b1, iters=400, delta=2e-4, delta_max=1e-2, verbose=False)
    say("polished: F %d S %d U %d worst %.3e" % (len(b1), e1["S"], e1["U"], e1["worst"]))
    if not (e1["S"] == 1 and e1["U"] == 1 and e1["worst"] > 0):
        say("enlarged body is not mono-monostatic after polishing; stop"); return
    import multiprocessing as mp
    mp.set_start_method("spawn")
    pool = mp.Pool(a.workers)
    beam = [(e1["worst"], b1.tolist())]
    while len(beam[0][1]) > target:
        F = len(beam[0][1])
        jobs = [(bb, [k], a.iters, 1e-6) for _, bb in beam for k in range(F)]
        res = pool.map(job, jobs, chunksize=2)
        good = sorted([(w, bb) for k, w, bb in res if w is not None and w > 0], key=lambda g: -g[0])
        say("F %d -> %d: %d of %d removals repaired" % (F, F - 1, len(good), len(jobs)), " ".join("%.1e" % w for w, _ in good[:6]))
        if not good:
            say("stuck at F", F); break
        seen, nb = set(), []
        for w, bb in good:
            key = round(w, 12)
            if key in seen:
                continue
            seen.add(key); nb.append((w, bb))
            if len(nb) == a.beam:
                break
        boosted = pool.map(boost, [(bb, 120) for _, bb in nb])
        beam = sorted([(w2, bb2) for w2, bb2 in boosted if w2 > 0], key=lambda g: -g[0])
        if not beam:
            say("boost failed at F", F - 1); break
        for r, (w, bb) in enumerate(beam):
            json.dump(bb, open(os.path.join(a.out, "F%d_b%d.json" % (len(bb), r)), "w"))
        say("  beam at F %d after polish:" % len(beam[0][1]), " ".join("%.2e" % w for w, _ in beam))
    say("finished at F", len(beam[0][1]) if beam else None)
    pool.close()


if __name__ == "__main__":
    main()
