"""Go through all cases of one kind for one hexahedron type and record the best value per case.
usage: run_cases.py TYPE KIND OUT.json [--workers N] [--starts S] [--cap C] [--limit L] [--minutes M]
TYPE cube|wedge, KIND pair|faces|verts.  value = largest smallest margin found; > 0 would mean feasible.
Stops by itself (terminating only its own pool) when a other heavy job run with 8 or more workers is seen."""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def init(name, seed):
    global TP, POOL, RNG, CASES
    import treecase
    TP = treecase.Type(name)
    RNG = np.random.default_rng(seed + os.getpid())
    POOL = TP.base_pool(120, RNG)


def work(args):
    ci, fpar, vpar, starts, cap = args
    import treecase
    st = treecase.random_starts(TP, POOL, starts, cap, RNG)
    res = treecase.solve_case(TP, fpar, vpar, st, cap)
    if not res:
        return ci, None
    res.sort(key=lambda r: -r[0])
    vals = [r[0] for r in res]
    # best value among the slender and among the compact results (to see the trend with slenderness)
    by = {}
    for lo, hi in ((0, 10), (10, 30), (30, 100), (100, 1e9)):
        v = [r[0] for r in res if lo <= r[2] < hi]
        by["%g-%g" % (lo, hi)] = max(v) if v else None
    return ci, dict(value=vals[0], slender=res[0][2], body=res[0][1].tolist(), n=len(res), median=float(np.median(vals)), by_slender=by)


def rrd_workers():
    try:
        out = subprocess.run(["pgrep", "-f", os.environ.get("YIELD_PATTERN") or "^$no-such-process"], capture_output=True, text=True).stdout
        return len(out.split())
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("type"); ap.add_argument("kind"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--starts", type=int, default=30)
    ap.add_argument("--cap", type=float, default=300.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--rrd-max", type=int, default=7)
    ap.add_argument("--resume", default="")
    a = ap.parse_args()
    import treecase
    tp = treecase.Type(a.type)
    cases = tp.cases(a.kind)
    if a.limit:
        rng = np.random.default_rng(5)
        cases = [cases[i] for i in rng.permutation(len(cases))[: a.limit]]
    print(time.strftime("%H:%M:%S"), a.type, a.kind, "cases", len(cases), "starts", a.starts, "cap", a.cap, flush=True)
    import multiprocessing as mp
    mp.set_start_method("spawn")
    res = {}
    if a.resume and os.path.exists(a.resume):
        res = {int(k): x for k, x in json.load(open(a.resume))["results"].items()}
        print("resuming with", len(res), "cases already done", flush=True)
    t0 = time.time(); last = t0; stopped = None
    with mp.Pool(a.workers, initializer=init, initargs=(a.type, 1234)) as pool:
        it = pool.imap_unordered(work, [(ci, f, v, a.starts, a.cap) for ci, (f, v) in enumerate(cases) if ci not in res], chunksize=1)
        for ci, r in it:
            if r is not None:
                r["fpar"], r["vpar"] = cases[ci]
                res[ci] = r
            now = time.time()
            if now - last > 45:
                last = now
                n = rrd_workers()
                best = max((x["value"] for x in res.values()), default=float("nan"))
                print(time.strftime("%H:%M:%S"), "done", len(res), "of", len(cases), "best %.5f" % best, "rrd", n, flush=True)
                json.dump(dict(type=a.type, kind=a.kind, cap=a.cap, starts=a.starts, ncases=len(cases), results=res), open(a.out, "w"))
                if n > a.rrd_max:
                    stopped = "a other heavy job run with %d workers is running" % n
                elif now - t0 > 60 * a.minutes:
                    stopped = "time limit of %g minutes" % a.minutes
                if stopped:
                    pool.terminate()
                    break
    json.dump(dict(type=a.type, kind=a.kind, cap=a.cap, starts=a.starts, ncases=len(cases), stopped=stopped, results=res), open(a.out, "w"))
    vals = np.array([x["value"] for x in res.values()])
    print(time.strftime("%H:%M:%S"), "finished" if not stopped else "STOPPED: " + stopped, "| cases done", len(res), "of", len(cases),
          "| best %.5f worst %.5f" % (vals.max(), vals.min()) if len(vals) else "", flush=True)


if __name__ == "__main__":
    main()
