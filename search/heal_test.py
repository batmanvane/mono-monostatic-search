"""Remove one face from a valid body and try to heal with SLP.  usage: heal_test.py BODY.json K NPROC ITERS"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np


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
    path, k, iters = args
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from slp import slp, evaluate
    b = np.array(json.load(open(path)), float)
    b2 = np.delete(b, k, axis=0)
    ev = evaluate(b2)
    if not ev["ok"]:
        return k, None, None, None
    t0 = time.time()
    bb, hist, ev2 = slp(b2, iters=iters, delta=2e-4, delta_max=5e-3, verbose=False, target=1e-6)
    return k, hist[0], ev2["worst"], (ev2["S"], ev2["U"], len(hist) - 1, round(time.time() - t0)), bb.tolist()


if __name__ == "__main__":
    path, K, nproc, iters = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    b = np.array(json.load(open(path)), float)
    ar = face_areas(b)
    cand = np.argsort(ar)[:K]
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(nproc) as pool:
        for res in pool.imap_unordered(job, [(path, int(k), iters) for k in cand]):
            print("face", res[0], "area %.2e" % ar[res[0]], "start", res[1], "-> worst", res[2], res[3], flush=True)
            if res[2] is not None and res[2] > 0:
                json.dump(res[4], open(path.replace(".json", f"_minus{res[0]}.json"), "w"))
