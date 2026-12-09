"""Random-start CMA-ES for a mono-monostatic polyhedron with F faces (exploratory).
usage: mm_random.py F [--workers N] [--hours H] [--loss hinge|min]"""
import argparse, json, os, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmcore import analyse, counts, loss_hinge, loss_minmargin  # noqa: E402


def worker(args):
    F, seed, deadline, out, lossname = args
    import cma
    rng = np.random.default_rng(seed)
    f = loss_hinge if lossname == "hinge" else loss_minmargin
    while time.time() < deadline:
        x0 = rng.normal(size=(F, 3)); x0 /= np.linalg.norm(x0, axis=1, keepdims=True)
        x0 *= np.exp(rng.normal(0, 0.1, (F, 1)))
        x0 = (x0 * np.exp(rng.uniform(-0.5, 0.5, 3))).ravel()
        es = cma.CMAEvolutionStrategy(x0, float(rng.choice([0.05, 0.15])), dict(
            seed=int(rng.integers(1, 2**31 - 1)), popsize=int(rng.choice([64, 128])), verbose=-9,
            maxfevals=1_500_000, tolfun=1e-13, tolx=1e-13, tolstagnation=3000,
            CMA_diagonal=0))
        while not es.stop() and time.time() < deadline:
            X = es.ask()
            es.tell(X, [f(x, F) for x in X])
        b = np.asarray(es.result.xbest).reshape(F, 3)
        r = analyse(b)
        S, U = counts(r) if r["ok"] else (None, None)
        with open(out, "a") as fh:
            fh.write(json.dumps(dict(F=F, seed=seed, loss=float(es.result.fbest), S=S, U=U,
                                     fevals=int(es.result.evaluations), b=b.tolist())) + "\n")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("F", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hours", type=float, default=0.2)
    ap.add_argument("--loss", default="hinge")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"random_F{a.F}_{a.loss}.jsonl")
    deadline = time.time() + a.hours * 3600
    import multiprocessing as mp
    with mp.Pool(a.workers) as pool:
        pool.map(worker, [(a.F, a.seed * 1000 + i, deadline, out, a.loss) for i in range(a.workers)])


if __name__ == "__main__":
    main()
