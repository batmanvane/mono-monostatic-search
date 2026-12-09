"""Weg A: phase map by massive multistart. For a target face count F, many random starts (cone, blade, egg), each
optimised locally by max-min SLP (raise the worst margin; no hinge sum, so no reward for flattening pairs). Records
the best worst margin per start; any start that ends mono-monostatic with fewer than 116 faces is saved.
Runs endlessly (or --hours), cycling through the face counts; results appended to OUTDIR/results.jsonl.
usage: phasemap.py OUTDIR [--Fs 20,30,40,60,80,100] [--workers 8] [--hours 1]"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rrdwait import yield_to_rrd


def egg_body(F, rng):
    n = rng.normal(size=(F, 3)); n /= np.linalg.norm(n, axis=1, keepdims=True)
    ax = np.array([1.0, rng.uniform(0.3, 0.9), rng.uniform(0.2, 0.8)])
    c = np.array([rng.uniform(0.1, 0.4), 0, 0])                 # off-centre: egg
    h = np.sqrt(((n * ax) ** 2).sum(1)) + n @ c * 0.0 + rng.uniform(0, 0.05, F)
    return n / h[:, None]


def start(F, rng):
    from monostable import cone_body, random_body
    kind = rng.choice(["cone", "blade", "egg"], p=[0.5, 0.25, 0.25])
    if kind == "cone":
        return cone_body(F, rng), kind
    if kind == "blade":
        return random_body(F, rng), kind
    return egg_body(F, rng), kind


def job(args):
    F, seed, outdir = args
    yield_to_rrd()
    from slp import evaluate, prune, slp
    rng = np.random.default_rng(seed)
    for _ in range(30):
        b0, kind = start(F, rng)
        b = prune(b0)
        if b is not None and len(b) >= 0.8 * F and evaluate(b)["ok"]:
            break
    else:
        return dict(F=F, seed=seed, kind="none", ok=False)
    t0 = time.time()
    try:
        bb, hist, ev = slp(b, iters=600, delta=1e-2, delta_max=5e-2, verbose=False, acyclic=False)
    except Exception as e:
        return dict(F=F, seed=seed, kind=kind, ok=False, err=str(e)[:80])
    res = dict(F=F, seed=seed, kind=kind, F0=len(b), F1=len(bb), S=int(ev["S"]), U=int(ev["U"]), worst=float(ev["worst"]),
               seconds=round(time.time() - t0, 1))
    res["ok"] = bool(ev["S"] == 1 and ev["U"] == 1 and ev["worst"] > 0)
    if res["ok"] or (ev["S"] + ev["U"] <= 4 and ev["worst"] > -1e-3):
        json.dump(bb.tolist(), open(os.path.join(outdir, "%s_F%d_seed%d.json" % ("OK" if res["ok"] else "near", len(bb), seed)), "w"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--Fs", default="20,30,40,60,80,100")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=40)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    Fs = [int(x) for x in a.Fs.split(",")]
    import multiprocessing as mp
    mp.set_start_method("spawn")
    t_end = time.time() + a.hours * 3600
    seed = int(time.time()) % 100000 * 1000
    out = open(os.path.join(a.out, "results.jsonl"), "a")
    with mp.Pool(a.workers) as pool:
        while time.time() < t_end:
            jobs = []
            for F in Fs:
                for _ in range(a.batch // len(Fs) + 1):
                    jobs.append((F, seed, a.out)); seed += 1
            for res in pool.imap_unordered(job, jobs):
                out.write(json.dumps(res) + "\n"); out.flush()
                if res.get("ok"):
                    print(time.strftime("%H:%M:%S"), "SUCCESS", res, flush=True)
                if time.time() > t_end:
                    break


if __name__ == "__main__":
    main()
