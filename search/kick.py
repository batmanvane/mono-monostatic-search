"""Approach A, stage 3: global kicks at a fixed number of faces. Each candidate applies one large-scale
deformation to the whole body and then polishes by max-min SLP; the question is whether any of them lands
in a region with a larger smallest margin than the start.
  affine kick:      x -> M x          (dual points b -> b M^-1)
  projective kick:  dual points b -> b + p   (a projective map of the body that keeps planes plane)
usage: kick.py BODY.json OUTDIR [--workers N] [--iters I]"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def job(args):
    b, tag, iters = args
    from slp import slp, evaluate, prune
    try:
        b2 = prune(np.array(b, float))
        if b2 is None:
            return tag, None, None, None
        ev = evaluate(b2)
        if not ev["ok"]:
            return tag, None, None, None
        w0 = ev["worst"]
        bb, hist, ev2 = slp(b2, iters=iters, delta=5e-4, delta_max=2e-2, verbose=False)
        ok = ev2["S"] == 1 and ev2["U"] == 1
        return tag, w0, (ev2["worst"] if ok else -abs(ev2["worst"])), bb.tolist()
    except Exception:
        return tag, None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--iters", type=int, default=200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from slp import evaluate
    b = np.array(json.load(open(a.start)), float)
    ev = evaluate(b); b = ev["a"].copy(); ev = evaluate(b)
    F = len(b)
    print(time.strftime("%H:%M:%S"), "start F", F, "worst %.3e" % ev["worst"], flush=True)
    n = b / np.linalg.norm(b, axis=1, keepdims=True)
    ez = -n[ev["root"]]
    apx = ev["Vc"][ev["apex"]]; apx = apx - (apx @ ez) * ez
    ex = apx / np.linalg.norm(apx); ey = np.cross(ez, ex)
    E = np.array([ex, ey, ez])
    cands = []
    for i, name in enumerate("xyz"):
        for eps in (-0.08, -0.03, -0.01, 0.01, 0.03, 0.08):
            M = np.eye(3) + eps * np.outer(E[i], E[i])                # stretch along one axis
            cands.append((b @ np.linalg.inv(M), "stretch_%s_%+.2f" % (name, eps)))
        for eps in (-0.03, -0.01, 0.01, 0.03):
            cands.append((b + eps * E[i] * np.linalg.norm(b, axis=1).mean(), "proj_%s_%+.2f" % (name, eps)))
    for (i, j) in ((0, 1), (0, 2), (1, 2), (1, 0), (2, 0), (2, 1)):
        for eps in (-0.03, 0.03):
            M = np.eye(3) + eps * np.outer(E[i], E[j])                # shear
            cands.append((b @ np.linalg.inv(M), "shear_%s%s_%+.2f" % ("xyz"[i], "xyz"[j], eps)))
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        res = pool.map(job, [(c.tolist(), tag, a.iters) for c, tag in cands], chunksize=1)
    rows = sorted([r for r in res if r[2] is not None], key=lambda r: -r[2])
    for tag, w0, w1, bb in rows:
        print("%-18s after kick %+.2e  after polish %+.2e  F %d" % (tag, w0, w1, len(bb)), flush=True)
    for r, (tag, w0, w1, bb) in enumerate(rows[:3]):
        if w1 > 0:
            json.dump(bb, open(os.path.join(a.out, "kick_rank%02d.json" % r), "w"))
    print(time.strftime("%H:%M:%S"), "done; start margin was %.3e" % ev["worst"], flush=True)


if __name__ == "__main__":
    main()
