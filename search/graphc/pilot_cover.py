"""Adaptive box cover of a neighbourhood of a body in an 11-dimensional slice of the plane coefficients.

The 18 coefficients of {N_i . y <= 1} (origin at the body's centroid, farthest vertex at distance 1) carry 7
symmetry directions (3 translations, 3 rotations, scale).  7 coefficients are frozen at their reference values
(chosen by pivoted QR on the infinitesimal symmetry generators, so the slice is transversal to the orbits);
the other 11 vary in the box  b_i,t in [b0_i,t - R |b0_i|, b0_i,t + R |b0_i|].  Every box gets its own certificate
(LP at the box centre) and is checked with outward-rounded intervals; undecided boxes are bisected along their
relatively widest free coordinate.
usage: pilot_cover.py BODYFILE R [--workers N] [--max-boxes M] [--out OUT.json]"""
import argparse, json, os, sys, time, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pilot as P


def slice_coords(b0):
    rows = []
    gens = [-b0.ravel()]                                       # scale
    for k in range(3):
        e = np.zeros(3); e[k] = 1.0
        gens.append(np.cross(e, b0).ravel())                   # rotations
        gens.append((b0 * b0[:, k:k + 1]).ravel())             # translations
    S = np.array(gens).T                                       # 18 x 7
    from scipy.linalg import qr
    _, _, piv = qr(S.T, pivoting=True)
    frozen = sorted(int(p) for p in piv[:7])
    return frozen


def cert_job(args):
    lo, hi = args
    c = 0.5 * (lo + hi)
    try:
        r = P.certificate_b(c.reshape(6, 3))
    except Exception:
        r = None
    if r is None or r[0] >= 0:
        return None
    return r[1], r[2]


def rrd_workers():
    try:
        return len(subprocess.run(["pgrep", "-f", os.environ.get("YIELD_PATTERN") or "^$no-such-process"], capture_output=True, text=True).stdout.split())
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("body"); ap.add_argument("R", type=float)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--max-boxes", type=int, default=200000)
    ap.add_argument("--out", default=""); ap.add_argument("--case", default="49")
    a = ap.parse_args()
    b0 = P.normalise_b(json.load(open(a.body))["results"][a.case]["body"])
    frozen = slice_coords(b0)
    free = [k for k in range(18) if k not in frozen]
    scale = np.repeat(np.linalg.norm(b0, axis=1), 3)
    lo0 = b0.ravel().copy(); hi0 = b0.ravel().copy()
    lo0[free] -= a.R * scale[free]; hi0[free] += a.R * scale[free]
    queue = [(lo0, hi0)]
    certified = excluded = 0; failed_lp = 0; checked = 0; t_check = 0.0; t0 = time.time(); depth_max = 0
    import multiprocessing as mp
    mp.set_start_method("spawn")
    stopped = None
    with mp.Pool(a.workers) as pool:
        while queue:
            if certified + excluded + len(queue) > a.max_boxes:
                stopped = "box budget %d reached" % a.max_boxes; break
            if rrd_workers() > 7:
                stopped = "other heavy job run started"; break
            batch, queue = queue[:4096], queue[4096:]
            certs = pool.map(cert_job, batch, chunksize=16)
            idx = [i for i, c in enumerate(certs) if c is not None]
            split = [batch[i] for i, c in enumerate(certs) if c is None]
            failed_lp += len(split)
            if idx:
                lo = np.array([batch[i][0] for i in idx]).reshape(-1, 6, 3); hi = np.array([batch[i][1] for i in idx]).reshape(-1, 6, 3)
                mu = np.array([certs[i][0] for i in idx]); w = np.array([certs[i][1] for i in idx])
                t1 = time.time(); st, ub = P.check_boxes_b(lo, hi, mu, w); t_check += time.time() - t1; checked += len(idx)
                certified += int((st == 1).sum()); excluded += int((st == 2).sum())
                split += [batch[idx[k]] for k in np.where(st == 0)[0]]
            for lo, hi in split:
                rel = (hi - lo) / scale
                k = free[int(np.argmax(rel[free]))]
                m = 0.5 * (lo[k] + hi[k])
                l2 = hi.copy(); l2[k] = m; h2 = lo.copy(); h2[k] = m
                queue.append((lo, l2)); queue.append((h2, hi))
            depth_max = max(depth_max, int(round(np.log2((hi0[free[0]] - lo0[free[0]]) / max(1e-300, min(h[free[0]] - l[free[0]] for l, h in queue[-2:])))) if split else 0))
    res = dict(R=a.R, certified=certified, excluded=excluded, open=len(queue), checked=checked, lp_failures=failed_lp,
               seconds=round(time.time() - t0, 1), check_seconds=round(t_check, 3), boxes_per_second_check=round(checked / max(t_check, 1e-9)),
               stopped=stopped, frozen=frozen)
    print(json.dumps(res), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
