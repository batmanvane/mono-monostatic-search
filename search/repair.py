"""Repair by truncation (in the spirit of futurum-dev's enlarge-then-prune): after the joint optimiser stops with extra
unstable vertices, cut each of them off with a new plane, optimise jointly again, and if the body becomes
mono-monostatic try removing other planes to get below the starting count.
usage: repair.py BODY.json OUTDIR --faces 10,51,... [--rounds 4] [--workers 8]"""
import argparse
import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slp import evaluate, prune
from joint import refine


def unstable_vertices(ev):
    """indices of vertices with negative free margin other than the apex"""
    Vc = ev["Vc"]
    W = Vc @ Vc.T
    ww = np.diag(W).copy()
    T = W / ww[:, None]
    np.fill_diagonal(T, -np.inf)
    dup = np.abs(Vc[:, None, :] - Vc[None, :, :]).max(axis=2) < 1e-10 * np.sqrt(ww.max())
    T[dup] = -np.inf
    t = T.max(axis=1) - 1.0
    return [int(k) for k in np.where(t < 0)[0] if not dup[k, ev["apex"]]]


def truncate(b, ev, ks, depth=0.01):
    """add one plane per vertex k, perpendicular to the radius, cutting off a fraction `depth` of its distance"""
    b = ev["a"].copy()
    new = [ev["Vc"][k] / (ev["Vc"][k] @ ev["Vc"][k]) / (1 - depth) for k in ks]
    return prune(np.vstack([b, np.array(new)]))


def attempt(args):
    b0, k, rounds, F0 = args
    log = []
    b = np.delete(np.array(b0, float), k, axis=0)
    b, ev, _ = refine(b, blocks=25)
    for rnd in range(rounds):
        if b is None or ev is None:
            log.append("lost"); break
        log.append("r%d F%d S%d U%d w%.1e" % (rnd, len(b), ev["S"], ev["U"], ev["worst"]))
        if ev["S"] == 1 and ev["U"] == 1 and ev["worst"] > 0:
            if len(b) < F0:
                return k, b.tolist(), log
            # feasible but not fewer faces: try removing each plane once more (cheap screening with refine)
            for j in np.argsort([0] * len(b)):
                pass
            best = None
            for j in range(len(b)):
                bj, evj, _ = refine(np.delete(b, j, axis=0), blocks=12)
                if bj is not None and evj["S"] == 1 and evj["U"] == 1 and evj["worst"] > 0 and len(bj) < F0:
                    return k, bj.tolist(), log + ["then removed %d" % j]
            log.append("feasible at F%d, no further removal" % len(b))
            return k, None, log
        if ev["S"] > 1:
            log.append("extra stable face, stop"); break
        ks = unstable_vertices(ev)
        b = truncate(b, ev, ks)
        if b is None:
            log.append("truncation failed"); break
        b, ev, _ = refine(b, blocks=25)
    return k, None, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start"); ap.add_argument("out")
    ap.add_argument("--faces", default=None)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    b = np.array(json.load(open(a.start)), float)
    F0 = len(b)
    faces = [int(x) for x in a.faces.split(",")] if a.faces else list(range(F0))
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        for k, bb, log in pool.imap_unordered(attempt, [(b.tolist(), k, a.rounds, F0) for k in faces]):
            print(time.strftime("%H:%M:%S"), "face %3d:" % k, "SUCCESS F%d" % len(bb) if bb else "no", "|", " ; ".join(log), flush=True)
            if bb:
                json.dump(bb, open(os.path.join(a.out, "F%d_face%d.json" % (len(bb), k)), "w"))


if __name__ == "__main__":
    main()
