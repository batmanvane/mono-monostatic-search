"""Second-order local solver for the max-min margin problem (SQP / interior point with exact Hessians from JAX).
    max tau   s.t.   m_r(b + d) >= tau  for every site r (best witness, or a forced one),   |d|_inf <= Delta,
                     optional: every short edge stays >= EDGE * mean edge (no collapse onto the threshold)
The combinatorics are frozen inside one solve and rebuilt between outer rounds.  scipy trust-constr gets the exact
constraint Jacobian and the exact Hessian of the Lagrangian sum_r v_r grad^2 m_r, so it sees the second-order
terms that cancel the first-order gain at the hill (see localpca.py).
Branches: for every extra unstable vertex the witness can be forced to each of its neighbours outside the hill.
usage: sqp.py BODY.json OUTDIR [--edge 0.004] [--rounds 30] [--branches] [--workers 6]"""
import json, sys, os, argparse, itertools, time, warnings, subprocess
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np


def setup():
    import jax
    jax.config.update("jax_enable_x64", True)


SC = 1e4          # internal scaling of margins and tau
R0 = None         # shortest allowed edge / mean edge, set from the start body


def build(ev, force, edge):
    """rows (kind, site, witness); force: {vertex: witness}"""
    import jax, jax.numpy as jnp
    from slp import _geom
    a, V = ev["a"], ev["Vc"]
    M = a @ a.T; nn = np.diag(M).copy(); R = M / nn[:, None]; np.fill_diagonal(R, -np.inf)
    sets = [set(int(x) for x in t) for t in ev["comb"]["trip"]]
    nV = len(V)
    dup = np.abs(V[:, None, :] - V[None, :, :]).max(axis=2) < 1e-10 * np.abs(V).max()
    adj = [[l for l in range(nV) if l != k and len(sets[k] & sets[l]) == 2 and not dup[k, l]] for k in range(nV)]
    W = V @ V.T; ww = np.diag(W).copy(); T = W / ww[:, None]
    fk, fj, vk, vj = [], [], [], []
    for i in range(len(a)):
        if i != ev["root"]:
            fk.append(i); fj.append(int(np.argmax(R[i])))
    apex = ev["apex"]
    for k in range(nV):
        if dup[k, apex] or not adj[k]:
            continue
        if any(dup[k, j] and j < k for j in range(nV)):
            continue
        vk.append(k); vj.append(force.get(k, max(adj[k], key=lambda l: T[k, l])))
    edges = sorted({(min(k, l), max(k, l)) for k in range(nV) for l in adj[k]})
    L = np.array([np.linalg.norm(V[k] - V[l]) for k, l in edges]); Lm = L.mean()
    short = [((k, l), x) for (k, l), x in zip(edges, L) if x < 0.05 * Lm] if edge > 0 else []
    ek = np.array([e[0][0] for e in short], int); el = np.array([e[0][1] for e in short], int)
    # floor per edge: edge * mean, but an edge that is already shorter may only not shrink further (feasible start)
    global R0
    if R0 is None:                      # fixed for the whole run: no edge may get shorter than the start's shortest
        R0 = 0.98 * L.min() / Lm
    floor = np.array([min(edge, max(R0, 0.0)) * Lm for _ in short])
    comb = ev["comb"]; trip, simp, sgn = comb["trip"], comb["simp"], comb["sgn"]
    fk, fj, vk, vj = map(lambda z: np.array(z, int), (fk, fj, vk, vj))
    # hull validity: every vertex stays inside every other nearby plane, so the frozen combinatorics stay true
    Vraw = np.linalg.solve(a[trip] * 0 + ev["b_in"][trip], np.ones((len(trip), 3, 1)))[..., 0]
    sl = 1.0 - Vraw @ ev["b_in"].T
    for k, t in enumerate(trip):
        sl[k, list(t)] = np.inf
    hk, hi = np.where(sl < 5e-2)

    def margins(bflat):
        b = bflat.reshape(-1, 3)
        A, Vc = _geom(b, trip, simp, sgn)
        s = (A[fj] * A[fk]).sum(1) / (A[fk] * A[fk]).sum(1) - 1.0
        t = (Vc[vj] * Vc[vk]).sum(1) / (Vc[vk] * Vc[vk]).sum(1) - 1.0
        out = [s, t]
        if len(ek):
            out.append(((Vc[ek] - Vc[el]) ** 2).sum(1) / floor ** 2 - 1.0)        # >= 0 : edge long enough
        if len(hk):
            Vr = jnp.linalg.solve(b[trip], jnp.ones((len(trip), 3, 1)))[..., 0]
            out.append((1.0 - (Vr[hk] * b[hi]).sum(1)) * 1e2 - 1e-9)                 # >= 0 : still a vertex
        return jnp.concatenate(out)
    nm = len(fk) + len(vk)
    return margins, nm, len(ek) + len(hk), (fk, vk, vj)


def solve_round(b, force, edge, Delta, maxiter):
    """variables u in [-1, 1]^n (x = x0 + u * Delta * scale) and t (tau = tau0 + t * TS); margin rows scaled by
    1/TS so that all quantities are O(1).  Returns the point and the TRUE minimum of the model margins there."""
    import jax, jax.numpy as jnp
    from scipy.optimize import minimize, NonlinearConstraint, Bounds
    from slp import evaluate
    ev = evaluate(b, acyclic=False)
    ev["b_in"] = np.asarray(b, float)
    margins, nm, ne, info = build(ev, force, edge)
    n = b.size; x0b = b.ravel().copy()
    h = Delta * np.abs(b).max()
    TS = 1e-6
    mj = jax.jit(margins)
    Jj = jax.jit(jax.jacfwd(margins))
    Hj = jax.jit(lambda x, v: jax.hessian(lambda y: jnp.dot(v, margins(y)))(x))
    c0 = np.asarray(mj(jnp.asarray(x0b)))
    tau0 = c0[:nm].min()
    w = np.ones(len(c0)); w[:nm] = 1.0 / TS

    def X(z):
        return x0b + z[:n] * h

    def cf(z):
        m = np.asarray(mj(jnp.asarray(X(z))))
        g = m.copy(); g[:nm] -= tau0 + z[n] * TS
        return g * w

    def cj(z):
        Jm = np.asarray(Jj(jnp.asarray(X(z)))) * h
        out = np.zeros((len(Jm), n + 1)); out[:, :n] = Jm; out[:nm, n] = -TS
        return out * w[:, None]

    def ch(z, v):
        H = np.asarray(Hj(jnp.asarray(X(z)), jnp.asarray(v * w))) * h ** 2
        out = np.zeros((n + 1, n + 1)); out[:n, :n] = H
        return out

    nc = NonlinearConstraint(cf, 0.0, np.inf, jac=cj, hess=ch)
    lo = np.r_[-np.ones(n), -np.inf]; hi = np.r_[np.ones(n), np.inf]
    z0 = np.r_[np.zeros(n), -1e-3]
    res = minimize(lambda z: -z[n], z0, jac=lambda z: np.r_[np.zeros(n), -1.0], hess=lambda z: np.zeros((n + 1, n + 1)),
                   method="trust-constr", constraints=[nc], bounds=Bounds(lo, hi),
                   options={"maxiter": maxiter, "gtol": 1e-10, "xtol": 1e-12, "verbose": 0,
                            "initial_tr_radius": 0.3, "initial_barrier_parameter": 1e-3, "initial_constr_penalty": 1.0})
    z = np.clip(res.x, np.r_[lo[:n], -np.inf], np.r_[hi[:n], np.inf])
    x = X(z)
    m = np.asarray(mj(jnp.asarray(x)))
    guard_ok = (m[nm:] >= -1e-12).all() if ne else True
    return x.reshape(-1, 3), (m[:nm].min() if guard_ok else -1.0), tau0


def run(args, force, tag, log):
    setup()
    from slp import evaluate
    b = evaluate(np.array(json.load(open(args.body)), float), acyclic=False)["a"].copy()
    e = evaluate(b, acyclic=False)
    best = (e["worst"], b)
    Delta = args.delta
    say = lambda *a: (log.write(" ".join(str(x) for x in a) + "\n"), log.flush())
    say(tag, "start F", len(b), "S", e["S"], "U", e["U"], "worst %.3e" % e["worst"], "force", force)
    for rnd in range(args.rounds):
        t0 = time.time()
        try:
            b1, tau, tau0 = solve_round(best[1], force, args.edge, Delta, args.maxiter)
        except Exception as ex:
            say(tag, "round", rnd, "failed", repr(ex)[:120]); Delta /= 3; continue
        e1 = evaluate(b1, acyclic=False)
        if not e1["ok"]:
            say(tag, "round", rnd, "combinatorics broke, Delta", Delta); Delta /= 3; continue
        ok = e1["worst"] > best[0] and tau > -0.5        # tau = -1 flags a violated edge or hull guard
        say(tag, "round %d Delta %.0e: model tau %+.3e (was %+.3e) | true worst %+.3e S%d U%d | %s | %.0fs" % (
            rnd, Delta, tau, tau0, e1["worst"], e1["S"], e1["U"], "accept" if ok else "reject", time.time() - t0))
        if ok:
            best = (e1["worst"], b1); Delta = min(Delta * 2, 1e-2)
            json.dump(b1.tolist(), open(os.path.join(args.out, "best_%s.json" % tag), "w"))
            if e1["S"] == 1 and e1["U"] == 1 and e1["worst"] > 0:
                out = os.path.join(args.out, "VALID_F%d_%s.json" % (len(b1), tag))
                json.dump(b1.tolist(), open(out, "w")); say(tag, "VALID ->", out)
                return out
        else:
            Delta /= 3
        if Delta < 1e-9:
            break
    json.dump(best[1].tolist(), open(os.path.join(args.out, "best_%s.json" % tag), "w"))
    return None


def branch_job(job):
    args, force, tag = job
    with open(os.path.join(args.out, "log_%s.txt" % tag), "w") as log:
        return run(args, force, tag, log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("body"); ap.add_argument("out")
    ap.add_argument("--edge", type=float, default=0.0)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--maxiter", type=int, default=300)
    ap.add_argument("--branches", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jobs = [(args, {}, "free")]
    if args.branches:
        setup()
        from slp import evaluate
        b = evaluate(np.array(json.load(open(args.body)), float), acyclic=False)["a"]
        ev = evaluate(b, acyclic=False)
        V = ev["Vc"]; W = V @ V.T; ww = np.diag(W).copy(); T = W / ww[:, None]
        sets = [set(int(x) for x in t) for t in ev["comb"]["trip"]]
        nV = len(V)
        adj = [[l for l in range(nV) if l != k and len(sets[k] & sets[l]) == 2] for k in range(nV)]
        tf = np.array([max(T[k, l] for l in adj[k]) - 1 if adj[k] else 1 for k in range(nV)])
        hill = [int(k) for k in np.where(tf < 0)[0] if k != ev["apex"]]
        far = max(hill, key=lambda k: ww[k]) if hill else None
        if far is not None:
            for l in adj[far]:
                if l not in hill:
                    jobs.append((args, {far: int(l)}, "v%dto%d" % (far, l)))
    from multiprocessing import Pool
    with Pool(min(args.workers, len(jobs))) as pool:
        res = pool.map(branch_job, jobs)
    found = [r for r in res if r]
    print("branches", len(jobs), "valid", found)
    for r in found:
        subprocess.run([sys.executable, "-W", "ignore", "verify.py", r], cwd=os.path.dirname(os.path.abspath(__file__)))


if __name__ == "__main__":
    main()
