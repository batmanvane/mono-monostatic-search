"""Joint optimisation of all planes through infeasible states (Weg 2).

Instead of repairing the single worst margin with linear programs (slp.py), minimise a smooth penalty over all
margins at once:
  Phi(b) = sum_faces softplus(kappa (m0 - c_i)) / kappa + sum_vertices softplus(kappa (m0 - t_k)) / kappa
with soft witnesses: c_i = (1/kappa) log sum_j exp(kappa s_ij) over the faces j that share a vertex with face i
(s_ij = a_j.a_i/|a_i|^2 - 1), and t_k likewise over the edge neighbours of vertex k. The witness can therefore switch
smoothly. The resting face (nearest) and the balancing corner (farthest) are excluded. Minimised by L-BFGS with
exact gradients (JAX), the combinatorics recomputed after every block, kappa raised step by step.
usage: joint.py BODY.json OUTDIR [--remove k] [--blocks 30] ...   or import refine()"""
import argparse
import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
from scipy.optimize import minimize
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slp import combinatorics, _geom, evaluate, prune


SQUARED = os.environ.get("JOINT_SQUARED", "0") == "1"   # squared hinge: tried, diverges (faces lost); off by default


def candidates(trip, F):
    """face -> faces sharing a vertex; vertex -> vertices sharing an edge (two planes)"""
    fn = [set() for _ in range(F)]
    for t in trip:
        for i in t:
            fn[i].update(int(j) for j in t if j != i)
    pairs = {}
    for k, t in enumerate(trip):
        s = sorted(int(x) for x in t)
        for e in ((s[0], s[1]), (s[0], s[2]), (s[1], s[2])):
            pairs.setdefault(e, []).append(k)
    vn = [set() for _ in range(len(trip))]
    for ks in pairs.values():
        for x in ks:
            vn[x].update(y for y in ks if y != x)
    def pad(rows):
        w = max(len(r) for r in rows)
        idx = np.zeros((len(rows), w), int); msk = np.zeros((len(rows), w))
        for i, r in enumerate(rows):
            r = sorted(r)
            idx[i, :len(r)] = r; msk[i, :len(r)] = 1
            idx[i, len(r):] = r[0] if r else 0
        return idx, msk
    return pad(fn), pad(vn)


def make_phi(trip, simp, sgn, fcand, fmask, vcand, vmask, fkeep, vkeep):
    trip, simp, sgn = jnp.asarray(trip), jnp.asarray(simp), jnp.asarray(sgn)
    fcand, fmask, vcand, vmask = jnp.asarray(fcand), jnp.asarray(fmask), jnp.asarray(vcand), jnp.asarray(vmask)
    fkeep, vkeep = jnp.asarray(fkeep), jnp.asarray(vkeep)

    def margins(bflat, kappa):
        b = bflat.reshape(-1, 3)
        a, Vc = _geom(b, trip, simp, sgn)
        aa = jnp.sum(a * a, axis=1)
        s = jnp.einsum("ijk,ik->ij", a[fcand], a) / aa[:, None] - 1.0
        s = jnp.where(fmask > 0, s, -1.0)
        c = jax.scipy.special.logsumexp(kappa * s, axis=1, b=fmask + 1e-30) / kappa
        vv = jnp.sum(Vc * Vc, axis=1)
        t = jnp.einsum("ijk,ik->ij", Vc[vcand], Vc) / vv[:, None] - 1.0
        t = jnp.where(vmask > 0, t, -1.0)
        tt = jax.scipy.special.logsumexp(kappa * t, axis=1, b=vmask + 1e-30) / kappa
        return c, tt

    def phi(bflat, kappa, m0):
        c, t = margins(bflat, kappa)
        pf = jax.nn.softplus(kappa * (m0 - c)) / kappa
        pv = jax.nn.softplus(kappa * (m0 - t)) / kappa
        if SQUARED:
            return jnp.sum(pf * pf * fkeep) + jnp.sum(pv * pv * vkeep)
        return jnp.sum(pf * fkeep) + jnp.sum(pv * vkeep)

    return jax.jit(jax.value_and_grad(phi)), jax.jit(margins)


def refine(b, blocks=30, inner=40, m0=2e-6, kappa0=1e4, kappa_max=3e7, say=None, delta=None):
    """returns (b, ev, history); success when ev S == 1, U == 1, worst > 0"""
    b = prune(np.array(b, float))
    hist = []
    kappa = kappa0
    for blk in range(blocks):
        if b is None:
            return None, None, hist
        ev = evaluate(b)
        if not ev["ok"]:
            return None, None, hist
        b = ev["a"].copy(); ev = evaluate(b)
        hist.append((len(b), ev["S"], ev["U"], ev["worst"], kappa))
        if say:
            say("block %2d F %d S %d U %d worst %+.3e kappa %.0e" % (blk, len(b), ev["S"], ev["U"], ev["worst"], kappa))
        if ev["S"] == 1 and ev["U"] == 1 and ev["worst"] > 0 and kappa >= 1e6:
            return b, ev, hist
        comb = ev["comb"]
        (fc, fm), (vc, vm) = candidates(comb["trip"], len(b))
        fkeep = np.ones(len(b)); fkeep[ev["root"]] = 0
        vkeep = np.ones(len(comb["trip"])); vkeep[ev["apex"]] = 0
        vg, _ = make_phi(comb["trip"], comb["simp"], comb["sgn"], fc, fm, vc, vm, fkeep, vkeep)
        x0 = b.ravel()

        def f(x):
            v, g = vg(jnp.asarray(x), kappa, m0)
            return float(v), np.asarray(g)

        bounds = None if delta is None else list(zip(x0 - delta, x0 + delta))   # trust region: no big drift
        res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": inner, "maxcor": 30})
        bn = prune(res.x.reshape(-1, 3))
        if bn is not None and evaluate(bn)["ok"]:
            b = bn
        kappa = min(kappa * 2.0, kappa_max)
    ev = evaluate(b) if b is not None else None
    return b, ev, hist


def job(args):
    b, k, blocks, delta = args
    try:
        b2 = np.delete(np.array(b, float), k, axis=0)
        bb, ev, hist = refine(b2, blocks=blocks, delta=delta)
        if bb is None:
            return k, None, None, hist
        ok = ev["S"] == 1 and ev["U"] == 1 and ev["worst"] > 0
        return k, (ev["worst"] if ok else None), bb.tolist(), [(F, S, U, w) for F, S, U, w, _ in hist]
    except Exception as e:  # noqa
        return k, None, None, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start"); ap.add_argument("out")
    ap.add_argument("--remove", type=int, default=None, help="remove only this face (test)")
    ap.add_argument("--blocks", type=int, default=30)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--delta", type=float, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    say = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    b = np.array(json.load(open(a.start)), float)
    if a.remove is not None:
        bb, ev, hist = refine(np.delete(b, a.remove, axis=0), blocks=a.blocks, say=say, delta=a.delta)
        say("result:", None if ev is None else (len(bb), ev["S"], ev["U"], ev["worst"]))
        return
    import multiprocessing as mp
    mp.set_start_method("spawn")
    with mp.Pool(a.workers) as pool:
        for k, w, bb, hist in pool.imap_unordered(job, [(b.tolist(), k, a.blocks, a.delta) for k in range(len(b))]):
            last = hist[-1] if isinstance(hist, list) and hist else hist
            say("face %3d: %s | last state %s" % (k, "SUCCESS worst %.2e" % w if w is not None else "no", last))
            if w is not None:
                json.dump(bb, open(os.path.join(a.out, "F%d_from_remove_%d.json" % (len(bb), k)), "w"))


if __name__ == "__main__":
    main()
