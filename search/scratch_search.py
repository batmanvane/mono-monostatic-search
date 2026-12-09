"""From-scratch search: SLP max-min (acyclic blockers) from random polytopes with F faces.
usage: scratch_search.py F [--workers N] [--hours H] [--iters I]"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np


def worker(args):
    F, seed, deadline, out, iters = args
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from slp import slp, evaluate
    rng = np.random.default_rng(seed)
    while time.time() < deadline:
        x0 = rng.normal(size=(F, 3)); x0 /= np.linalg.norm(x0, axis=1, keepdims=True)
        x0 *= np.exp(rng.normal(0, rng.choice([0.05, 0.2]), (F, 1)))
        x0 = x0 * np.exp(rng.uniform(-0.4, 0.4, 3))
        ev = evaluate(x0)
        if not ev["ok"]:
            continue
        try:
            b, hist, ev = slp(x0, iters=iters, delta=5e-3, delta_max=5e-2, verbose=False)
        except Exception as e:
            continue
        rec = dict(F=F, seed=seed, start=hist[0], worst=ev["worst"], S=ev["S"], U=ev["U"], its=len(hist) - 1, b=b.tolist())
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("F", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hours", type=float, default=0.1)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"scratch_F{a.F}.jsonl")
    deadline = time.time() + a.hours * 3600
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        pool.map(worker, [(a.F, a.seed * 1000 + i, deadline, out, a.iters) for i in range(a.workers)])


if __name__ == "__main__":
    main()
