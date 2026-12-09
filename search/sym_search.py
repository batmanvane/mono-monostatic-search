"""From-scratch search for a mono-monostatic polyhedron with C_m symmetry about the z axis.
Faces: root (normal -z) + K orbits of m faces  ->  F = m K + 1.  Parameters: root distance and one dual point
per orbit.  Feasibility by SLP on the summed deficit (as slp_l1), restricted to the symmetric subspace.
usage: sym_search.py m K [--workers N] [--hours H] [--tag T]"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def rotz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def sym_map(m, K):
    """Linear map p -> b.ravel():  p = (h-inverse of root, K generators)."""
    F = m * K + 1
    M = np.zeros((3 * F, 1 + 3 * K))
    M[2, 0] = -1.0
    for k in range(K):
        for j in range(m):
            r = 1 + k * m + j
            M[3 * r:3 * r + 3, 1 + 3 * k:4 + 3 * k] = rotz(2 * np.pi * j / m)
    return M


def extract(a, m):
    """Parameters of a symmetric, centred dual point set (root first, orbits in blocks of m)."""
    K = (len(a) - 1) // m
    return np.concatenate([[-a[0, 2]], a[1::m][:K].ravel()])


def sym_prune(b, m):
    """Drop whole orbits that have become redundant. Returns b or None."""
    from slp import combinatorics
    for _ in range(len(b)):
        comb = combinatorics(b)
        if comb is None:
            return None
        if "redundant" not in comb:
            return b
        red = set(comb["redundant"])
        if 0 in red:
            return None
        orbits = sorted({(r - 1) // m for r in red})
        keep = [0] + [1 + k * m + j for k in range((len(b) - 1) // m) if k not in orbits for j in range(m)]
        b = b[keep]
    return None


def deficit(ev, m0):
    return float(np.clip(m0 - ev["s"][ev["fi"]], 0, None).sum() + np.clip(m0 - ev["t"][ev["vk"]], 0, None).sum())


def sym_l1(b, m, m0=2e-3, iters=600, delta=2e-2, delta_max=1e-1, delta_min=1e-7, maximise=0):
    """SLP on the deficit in the symmetric subspace; afterwards `maximise` iterations of max-min."""
    import jax, jax.numpy as jnp
    from scipy.optimize import linprog
    from slp import evaluate, _margins
    b = sym_prune(np.array(b, float), m)
    if b is None:
        return None
    ev = evaluate(b)
    if not ev["ok"]:
        return None
    b = ev["a"].copy(); ev = evaluate(b)
    if not ev["ok"]:
        return None
    phi = deficit(ev, m0)
    jac = jax.jacfwd(_margins)
    phase = "l1"
    left = maximise
    for it in range(iters + maximise):
        if phase == "l1" and phi == 0.0:
            if left == 0:
                break
            phase = "max"
        if phase == "max":
            if left == 0:
                break
            left -= 1
        K = (len(b) - 1) // m
        M = sym_map(m, K)
        comb = ev["comb"]
        args = (comb["trip"], comb["simp"], comb["sgn"], ev["fi"], ev["fp"], ev["vk"], ev["vq"])
        x = jnp.asarray(b.ravel())
        c = np.asarray(_margins(x, *args))
        J = np.asarray(jac(x, *args)) @ M
        n = M.shape[1]
        improved = False
        while delta >= delta_min:
            if phase == "l1":
                act = c < m0 + 0.1
                ca, Ja = c[act], J[act]
                r = len(ca)
                A_ub = np.hstack([-Ja, -np.eye(r)])
                cost = np.concatenate([np.zeros(n), np.ones(r)])
                bounds = [(-delta, delta)] * n + [(0, None)] * r
                res = linprog(cost, A_ub=A_ub, b_ub=ca - m0, bounds=bounds, method="highs")
            else:
                A_ub = np.hstack([-J, np.ones((len(c), 1))])
                cost = np.zeros(n + 1); cost[-1] = -1.0
                bounds = [(-delta, delta)] * n + [(None, None)]
                res = linprog(cost, A_ub=A_ub, b_ub=c, bounds=bounds, method="highs")
            if res.status != 0:
                delta *= 0.5
                continue
            bn = sym_prune(b + (M @ res.x[:n]).reshape(-1, 3), m)
            ev2 = evaluate(bn) if bn is not None else dict(ok=False)
            if ev2["ok"]:
                bn = ev2["a"].copy(); ev2 = evaluate(bn)
            if ev2["ok"]:
                if phase == "l1":
                    phi2 = deficit(ev2, m0)
                    good = phi2 < phi
                    gain_ok = (phi - phi2) > 0.5 * (phi - res.fun)
                else:
                    good = ev2["worst"] > ev["worst"]
                    gain_ok = (ev2["worst"] - ev["worst"]) > 0.5 * (res.x[-1] - ev["worst"])
                if good:
                    if gain_ok:
                        delta = min(delta * 2.0, delta_max)
                    b, ev = bn, ev2
                    phi = deficit(ev, m0)
                    improved = True
                    break
            delta *= 0.5
        if not improved:
            break
    return b, ev, phi


def random_start(rng, m, K):
    """Rings of m faces: elevation of the normal rising from the bottom to the top, distances rising."""
    lo = rng.uniform(-80, -40); hi = rng.uniform(20, 75)
    el = np.sort(rng.uniform(lo, hi, K)) if rng.random() < 0.5 else np.linspace(lo, hi, K) + rng.normal(0, 4, K)
    el = np.radians(el)
    h0 = 1.0
    growth = rng.uniform(0.02, 0.35)
    h = h0 * np.exp(np.cumsum(rng.uniform(0.2, 1.0, K)) * growth) * rng.uniform(1.0, 1.6)
    mode = rng.integers(3)
    if mode == 0:
        az = rng.uniform(0, 2 * np.pi, K)
    elif mode == 1:
        az = (np.arange(K) % 2) * np.pi / m + rng.normal(0, 0.15, K)
    else:
        az = np.cumsum(rng.uniform(0.2, 1.2, K)) * rng.choice([-1, 1])
    gens = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1) / h[:, None]
    p = np.concatenate([[1.0 / h0], gens.ravel()])
    return (sym_map(m, K) @ p).reshape(-1, 3)


def worker(args):
    m, K, seed, deadline, out = args
    sys.path.insert(0, HERE)
    rng = np.random.default_rng(seed)
    n = 0
    while time.time() < deadline:
        n += 1
        b0 = random_start(rng, m, K)
        try:
            r = sym_l1(b0, m, maximise=40)
        except Exception as e:                      # noqa: BLE001
            continue
        if r is None:
            continue
        b, ev, phi = r
        rec = dict(m=m, K0=K, F=len(b), seed=seed, n=n, phi=phi, worst=ev["worst"], S=ev["S"], U=ev["U"])
        if ev["S"] == 1 and ev["U"] == 1:
            rec["b"] = b.tolist()
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    return n


if __name__ == "__main__":
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("m", type=int); ap.add_argument("K", type=int)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--hours", type=float, default=0.25)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = os.path.join(HERE, "runs", "sym_m%d_K%d%s.jsonl" % (a.m, a.K, a.tag))
    deadline = time.time() + 3600 * a.hours
    with mp.get_context("spawn").Pool(a.workers) as pool:
        ns = pool.map(worker, [(a.m, a.K, 1000 * a.m + 17 * a.K + s, deadline, out) for s in range(a.workers)])
    print("done", sum(ns), "starts ->", out)
