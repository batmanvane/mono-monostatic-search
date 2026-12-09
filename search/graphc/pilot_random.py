"""Certifiable box size at random valid cube-type bodies (labelled as in pilot.TRIP), case 49."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def job(seed):
    import pilot as P, pilot_measure as M
    from scipy.spatial import ConvexHull
    import itertools
    rng = np.random.default_rng(seed)
    tripset = set(P.TRIP)
    while True:
        n = rng.normal(size=(6, 3)); n /= np.linalg.norm(n, axis=1, keepdims=True)
        b = n / rng.uniform(0.6, 1.6, size=(6, 1))
        try:
            hull = ConvexHull(b)
        except Exception:
            continue
        if len(hull.vertices) < 6 or (hull.equations[:, 3] >= -1e-9).any():
            continue
        trip = {tuple(sorted(int(x) for x in s)) for s in hull.simplices}
        if len(trip) != 8:
            continue
        perm = next((p for p in itertools.permutations(range(6)) if {tuple(sorted(p[f] for f in t)) for t in trip} == tripset), None)
        if perm is None:
            continue
        bb = np.empty_like(b)
        for f in range(6):
            bb[perm[f]] = b[f]
        break
    b0 = P.normalise_b(bb)
    V = P.vertices(b0, np.ones(6))
    phi, mu, w = P.certificate_b(b0)
    return dict(phi=float(phi), slender=P.slenderness(b0, np.ones(6), V), eps=M.radius_interval(b0, mu, w),
                eps_ideal=M.radius_ideal(b0, mu, w, rng, samples=200))


if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(12) as pool:
        res = pool.map(job, range(120))
    json.dump(res, open(os.path.join(HERE, "results", "pilot_random_eps.json"), "w"))
    e = np.array([r["eps"] for r in res]); ei = np.array([r["eps_ideal"] for r in res]); ph = np.array([r["phi"] for r in res]); sl = np.array([r["slender"] for r in res])
    q = lambda a: " / ".join("%.1e" % v for v in np.percentile(a, [10, 50, 90]))
    print("random valid cube-type bodies:", len(res), "| Phi* 10/50/90%%: %s | slenderness: %s" % (q(ph), q(sl)))
    print("certified relative half-width eps, interval: %s | ideal (same certificate): %s" % (q(e), q(ei)))
    print("boxes per unit volume of the 11-dim slice, (2 eps)^-11, median: interval %.1e, ideal %.1e" % (np.median((2 * e) ** -11.0), np.median((2 * ei) ** -11.0)))
