"""Greedy face removal with SLP healing.
usage: decimate.py START.json [--workers N] [--iters I] [--target T] [--stop F]
Each round: remove one face (candidates = smallest faces first), heal by SLP max-min in parallel,
keep the healed body with the largest min margin.  Every accepted body is saved to runs/decim/F###.json.
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def face_areas(b):
    from slp import combinatorics
    comb = combinatorics(b)
    V, simp, trip = comb["V"], comb["simp"], comb["trip"]
    areas = np.zeros(len(b))
    for tri in simp:
        common = set(trip[tri[0]]) & set(trip[tri[1]]) & set(trip[tri[2]])
        p, q, r = V[tri]
        ar = 0.5 * np.linalg.norm(np.cross(q - p, r - p))
        for i in common:
            areas[i] += ar
    return areas


def job(args):
    b, k, iters, target = args            # k: list of face indices to remove together
    from slp import slp, evaluate, prune
    try:
        b2 = np.delete(np.array(b, float), k, axis=0)
        b2 = prune(b2)
        if b2 is None:
            return k, None, None
        ev = evaluate(b2)
        if not ev["ok"]:
            return k, None, None
        bb, hist, ev2 = slp(b2, iters=iters, delta=2e-4, delta_max=5e-3, verbose=False, target=target)
        ok = ev2["worst"] > 0 and ev2["S"] == 1 and ev2["U"] == 1
        return k, (ev2["worst"] if ok else -abs(ev2["worst"]) - 1e-12), bb.tolist()
    except Exception as e:  # noqa
        return k, None, None


def boost(args):
    b, iters = args
    from slp import slp
    bb, hist, ev = slp(np.array(b, float), iters=iters, delta=2e-4, delta_max=5e-3, verbose=False)
    return ev["worst"], bb.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start")
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--target", type=float, default=1e-5)
    ap.add_argument("--stop", type=int, default=6)
    ap.add_argument("--maxfails", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "decim"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.txt"), "a")

    def say(*x):
        msg = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(msg, flush=True); log.write(msg + "\n"); log.flush()

    from slp import evaluate
    b = np.array(json.load(open(a.start)), float)
    ev = evaluate(b)
    assert ev["ok"] and ev["S"] == 1 and ev["U"] == 1 and ev["worst"] > 0, "start is not mono-monostatic"
    say("start F", len(b), "worst %.3e" % ev["worst"])
    import multiprocessing as mp
    mp.set_start_method("spawn")
    pool = mp.Pool(a.workers)
    fails = 0
    mult = 1
    rng = np.random.default_rng(12345)
    while len(b) > a.stop:
        F = len(b)
        order = np.argsort(face_areas(b))
        pool_small = [int(k) for k in order[: max(3 * a.workers, 4 * mult)]]
        done = False
        rounds = [(mult, a.iters + 10 * (mult - 1))]
        if mult > 1:
            rounds.append((1, a.iters))
        rounds.append((0, 3 * a.iters))           # 0: every single face
        for m, iters in rounds:
            if m == 0:
                cand = [[int(k)] for k in order]
            elif m == 1:
                cand = [[k] for k in pool_small[: a.workers]]
            else:
                cand = [pool_small[:m]] + [sorted(int(x) for x in rng.choice(pool_small, size=m, replace=False))
                                           for _ in range(a.workers - 1)]
            res = pool.map(job, [(b.tolist(), k, iters, a.target) for k in cand])
            good = [(w, k, bb) for k, w, bb in res if w is not None and w > 0]
            frac = len(good) / len(cand)
            if good:
                w, k, bb = max(good, key=lambda g: g[0])
                b = np.array(bb)
                json.dump(b.tolist(), open(os.path.join(a.out, "F%03d.json" % len(b)), "w"))
                say("F", len(b), "removed", k, "worst %.3e" % w, "healed %d/%d" % (len(good), len(cand)), "mult", m)
                done = True
                if m >= 1:
                    if frac >= 0.45:
                        mult = m + 1
                    elif frac < 0.15:
                        mult = max(1, m - 1)
                    else:
                        mult = m
                break
            else:
                say("F", F, "nothing healed with mult", m)
                mult = 1
        if not done:
            fails += 1
            say("F", F, "no removal healed; boosting margin (attempt %d)" % fails)
            if fails > a.maxfails:
                break
            w, bb = boost((b.tolist(), 150))
            say("boost -> worst %.3e" % w)
            b = np.array(bb)
            json.dump(b.tolist(), open(os.path.join(a.out, "F%03d_boost%d.json" % (len(b), fails)), "w"))
        else:
            fails = 0
    say("stopped at F", len(b))


if __name__ == "__main__":
    main()
